# Copyright 2026 The Coval Benchmarks Authors
# SPDX-License-Identifier: Apache-2.0

"""Quality sweep: every item of every dataset through a model, once per model version.

A run opens a sweep for each model version and dataset version that has none,
which queues every item of the dataset. For TTS an item is a prompt in one of
the model's voices. It then sends each unfinished sweep's queued items to the
provider, one at a time. An item that gets a result leaves
the queue. One the provider fails loses a try and is run again on a later run
while it has tries left. A run stops starting new items when its time is up,
and the next run carries on from the queue.

Each provider call holds the model lock, the same one the latency probe takes.
A run also claims a model for as long as it works on it and skips one another
run has claimed, so several runs started together spread across models.
A clean transcript is scored for WER as soon as it's stored. For TTS the
transcript is Whisper's reading of the synthesized audio, and the audio is
kept in the artifact bucket.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Mapping
from contextlib import AsyncExitStack
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast

import structlog
from typesafe_sdk import AsyncTypeSafeClient

from coval_bench import gcs, telemetry
from coval_bench.arena.provider_health import BENCHING_REASONS, classify_failure
from coval_bench.config import require_capture_bucket
from coval_bench.datasets.loader import dataset_manifest, stt_item_fetcher
from coval_bench.datasets.suite import SWEEP_STT_DATASETS, SWEEP_TTS_DATASETS
from coval_bench.db.conn import lifespan_pool
from coval_bench.db.metric_store import MetricStore
from coval_bench.db.model_lock import model_claim, model_lock, model_lock_key
from coval_bench.db.registry_store import RegistryStore, _registered
from coval_bench.db.sweep_store import (
    Pool,
    Score,
    Sweep,
    Timings,
    complete_sweep,
    open_sweeps,
    queued_count,
    queued_items,
    record_failure,
    store_result,
    store_scores,
    unfinished_sweeps,
    unscored_results,
)
from coval_bench.metrics import compute_cer, compute_judgejev, compute_ttfs, compute_wer
from coval_bench.metrics.judgejev import JUDGEJEV_VERSION
from coval_bench.metrics.wer import NORM_VERSION
from coval_bench.providers._http_session import close_all as _close_http_clients
from coval_bench.registries import Benchmark, Metric
from coval_bench.runner.model_selection import _scheduled
from coval_bench.runner.provider_call import (
    _STT_TIMEOUT_S,
    _TTS_TIMEOUT_S,
    _get_stt_providers,
    _get_tts_providers,
    _read_pcm16,
    _stt_silent_failure,
    _trim_to_speech_end,
    _truncate,
)
from coval_bench.runner.retry import with_retry

if TYPE_CHECKING:
    from coval_bench.config import Settings
    from coval_bench.datasets.manifest import Manifest, STTManifestItem, TTSManifestItem
    from coval_bench.registries import RegisteredModel

logger = structlog.get_logger("coval_bench.sweep")

Kind = Literal["stt", "tts"]


@dataclass
class SweepSummary:
    models: int = 0
    opened: int = 0
    called: int = 0
    failed: int = 0
    scored: int = 0
    completed: int = 0


_PROGRESS_EVERY_S = 600.0
_RESCORE_BATCH = 10
_SWEEP_TTS_TIMEOUT_S = 120


@dataclass
class _Progress:
    next_at: float


@dataclass(frozen=True)
class _Output:
    transcript: str | None = None
    timings: Timings = Timings()
    audio_uri: str | None = None
    error: str | None = None
    status_code: int | None = None
    failed_at: Literal["provider", "whisper", "upload"] = "provider"


def _stt_items(manifest: Manifest) -> list[STTManifestItem]:
    return cast("list[STTManifestItem]", manifest.items)


@dataclass(frozen=True)
class _Item:
    sample_id: str
    voice: str
    reference: str
    raw: Any


def _items(kind: Kind, entry: RegisteredModel, manifest: Manifest) -> list[_Item]:
    """What a sweep of *manifest* has to run for *entry*; the voice is empty for STT."""
    if kind == "stt":
        return [
            _Item(item.sample_id or item.path, "", item.transcript, item)
            for item in _stt_items(manifest)
        ]
    voices = [voice.id for voice in entry.voices] or [entry.voice or ""]
    prompts = cast("list[TTSManifestItem]", manifest.items)
    return [
        _Item(prompt.testcase_id, voice, prompt.spoken_reference or prompt.transcript, prompt)
        for prompt in prompts
        for voice in voices
    ]


@dataclass(frozen=True)
class Scorer:
    """How a metric counts errors, and the version its scores are stored under."""

    version: str
    counts: Callable[[str, str], Awaitable[tuple[float, int]]]


async def _wer_counts(reference: str, transcript: str) -> tuple[float, int]:
    wer = compute_wer(reference, transcript)
    return wer.substitutions + wer.deletions + wer.insertions, wer.reference_words


async def _cer_counts(reference: str, transcript: str) -> tuple[float, int]:
    cer = compute_cer(reference, transcript)
    return cer.errors, cer.reference_chars


_SCORERS: dict[Metric, Scorer] = {
    Metric.WER: Scorer(NORM_VERSION, _wer_counts),
    Metric.STT_TTS_CER: Scorer(NORM_VERSION, _cer_counts),
}


async def _score(metric: Metric, scorer: Scorer, reference: str, transcript: str) -> Score:
    errors, reference_units = await scorer.counts(reference, transcript)
    return Score(
        metric=metric,
        metric_version=scorer.version,
        errors=errors,
        reference_units=reference_units,
    )


def _references(kind: Kind, manifest: Manifest) -> dict[str, str]:
    if kind == "stt":
        return {item.sample_id or item.path: item.transcript for item in _stt_items(manifest)}
    prompts = cast("list[TTSManifestItem]", manifest.items)
    return {prompt.testcase_id: prompt.spoken_reference or prompt.transcript for prompt in prompts}


async def _rescore(
    kind: Kind,
    pool: Pool,
    manifests: Mapping[str, Manifest],
    scorers: Mapping[Metric, Scorer],
    deadline: float,
) -> None:
    """Score each metric on the stored transcripts that lack it at the scorer's version.

    Only sweeps of a model's current version are scored. Scores are stored a few
    transcripts at a time until *deadline*, and the rest wait for the next run, as does a
    transcript that fails to score or whose sample has left the manifest.
    """
    loop = asyncio.get_running_loop()
    references = {
        dataset_id: _references(kind, manifest) for dataset_id, manifest in manifests.items()
    }

    async def rescore(
        metric: Metric, scorer: Scorer, row: Mapping[str, Any]
    ) -> tuple[int, Score] | None:
        reference = references[row["dataset_id"]].get(row["sample_id"])
        if reference is None:
            logger.error(
                "sweep_result_reference_missing",
                dataset=row["dataset_id"],
                sample_id=row["sample_id"],
            )
            return None
        try:
            return row["result_id"], await _score(metric, scorer, reference, row["transcript"])
        except Exception:
            logger.exception("sweep_result_not_rescored", metric=metric, result_id=row["result_id"])
            return None

    for metric, scorer in scorers.items():
        rows = await unscored_results(
            pool,
            metric=metric,
            metric_version=scorer.version,
            datasets={dataset_id: manifest.version for dataset_id, manifest in manifests.items()},
        )
        stored = 0
        for start in range(0, len(rows), _RESCORE_BATCH):
            if loop.time() >= deadline:
                logger.info(
                    "sweep_rescore_out_of_time", kind=kind, metric=metric, left=len(rows) - start
                )
                return
            batch = rows[start : start + _RESCORE_BATCH]
            scored = await asyncio.gather(*(rescore(metric, scorer, row) for row in batch))
            scores = [score for score in scored if score is not None]
            if scores:
                await store_scores(pool, scores)
                stored += len(scores)
        if stored:
            logger.info("sweep_results_rescored", kind=kind, metric=metric, results=stored)


async def _run_stt(
    entry: RegisteredModel,
    item: _Item,
    *,
    fetch: Any,  # noqa: ANN401 — the dataset's item fetcher
    settings: Settings,
    pool: Any,  # noqa: ANN401 — the connection pool
    log: Any,  # noqa: ANN401 — a bound structlog logger
) -> _Output | None:
    """Transcribe one clip. None when the item should just be left for the next run."""
    try:
        clip = await asyncio.to_thread(fetch, item.raw)
        pcm, _ = _trim_to_speech_end(
            _read_pcm16(clip.path), clip.duration_sec, clip.speech_end_offset_ms
        )
    except Exception:
        log.exception("sweep_item_not_loaded")
        return None
    try:
        provider_cls = _get_stt_providers()[entry.provider]
        key = model_lock_key(entry, provider_cls)
        async with model_lock(pool, key, timeout_s=_STT_TIMEOUT_S) as held:
            if not held:
                log.warning("sweep_item_skipped", reason="model busy")
                return None
            async with asyncio.timeout(_STT_TIMEOUT_S):
                result = await provider_cls(settings, entry.model).measure_ttft(
                    pcm, 1, 2, 16000, 0.1
                )
    except Exception as exc:
        return _Output(error=_truncate(str(exc) or type(exc).__name__))
    final = result.audio_to_final_seconds
    offset_ms = clip.speech_end_offset_ms
    return _Output(
        transcript=result.complete_transcript,
        timings=Timings(
            ttft_seconds=result.ttft_seconds,
            audio_to_final_seconds=final,
            ttfs_seconds=(
                None
                if final is None or offset_ms is None
                else compute_ttfs(final, offset_ms / 1000.0)
            ),
        ),
        error=result.error or _stt_silent_failure(result),
    )


async def _transcribe_with_whisper(audio_path: Path, settings: Settings) -> str:
    """Transcribe *audio_path* with OpenAI ``whisper-1`` and return the text.

    Used by the TTS path to compute WER against the synthesized audio.
    Retries once on OpenAI's transient gateway 404s (the SDK retries 429/5xx
    itself but not 404); otherwise raises on API error — caller handles and
    records as a failed Result.
    """
    import openai

    api_key = settings.openai_api_key
    if api_key is None:
        raise RuntimeError("openai_api_key is required for TTS-WER computation")

    client = openai.AsyncOpenAI(api_key=api_key.get_secret_value())

    async def attempt() -> str:
        with audio_path.open("rb") as fh:
            response = await client.audio.transcriptions.create(
                model="whisper-1",
                file=fh,
            )
        return str(response.text)

    return await with_retry(attempt, max_attempts=2, retry_on=(openai.NotFoundError,))


def _uploader(settings: Settings) -> Callable[[str, Path], str]:
    """A function that puts a file in the artifact bucket under a key and returns its URI."""
    require_capture_bucket(settings)
    bucket = gcs.client().bucket(settings.benchmark_artifact_bucket)

    def upload(key: str, path: Path) -> str:
        bucket.blob(key).upload_from_filename(str(path))
        return f"gs://{bucket.name}/{key}"

    return upload


async def _run_tts(
    entry: RegisteredModel,
    item: _Item,
    *,
    sweep_id: int,
    upload: Callable[[str, Path], str],
    settings: Settings,
    pool: Any,  # noqa: ANN401 — the connection pool
    log: Any,  # noqa: ANN401 — a bound structlog logger
) -> _Output | None:
    """Synthesize one prompt in one voice, transcribe the audio with Whisper and keep it.

    None when the item should just be left for the next run. A Whisper or upload
    failure counts against the item like a provider one: the provider has been paid by
    then, so an item that never ran out of tries would be paid for on every run. The
    local copy of the audio is always deleted.
    """
    try:
        provider_cls = _get_tts_providers()[entry.provider]
        key = model_lock_key(entry, provider_cls)
        async with model_lock(pool, key, timeout_s=_TTS_TIMEOUT_S) as held:
            if not held:
                log.warning("sweep_item_skipped", reason="model busy")
                return None
            async with asyncio.timeout(_SWEEP_TTS_TIMEOUT_S):
                result = await provider_cls(
                    settings=settings, model=entry.model, voice=item.voice or None
                ).synthesize(item.raw.transcript)
    except Exception as exc:
        return _Output(error=_truncate(str(exc) or type(exc).__name__))
    timings = Timings(ttfa_ms=result.ttfa_ms)
    audio_path = result.audio_path
    try:
        if result.error:
            return _Output(timings=timings, error=result.error, status_code=result.status_code)
        if audio_path is None or not audio_path.exists():
            return _Output(timings=timings, error="no audio produced")
        try:
            transcript = await _transcribe_with_whisper(audio_path, settings)
        except Exception as exc:
            return _Output(timings=timings, error=_truncate(f"whisper: {exc}"), failed_at="whisper")
        key = f"sweeps/{sweep_id}/{item.sample_id}/{item.voice}{audio_path.suffix}"
        try:
            audio_uri = await asyncio.to_thread(upload, key, audio_path)
        except Exception as exc:
            return _Output(timings=timings, error=_truncate(f"upload: {exc}"), failed_at="upload")
        return _Output(transcript=transcript, timings=timings, audio_uri=audio_uri)
    finally:
        if audio_path is not None:
            audio_path.unlink(missing_ok=True)


async def _work_sweep(
    kind: Kind,
    entry: RegisteredModel,
    sweep: Sweep,
    manifest: Manifest,
    *,
    settings: Settings,
    pool: Any,  # noqa: ANN401 — the connection pool
    deadline: float,
    summary: SweepSummary,
    progress: _Progress,
    scorers: Mapping[Metric, Scorer],
) -> bool:
    """Run a sweep's queued items until they're done or time is up. False when time ran out.

    A dead or unfunded key stops the sweep for this run and costs its items no tries.
    """
    loop = asyncio.get_running_loop()
    if kind == "stt":
        fetch = stt_item_fetcher(sweep.dataset_id, settings=settings)
        run = partial(_run_stt, entry, fetch=fetch, settings=settings, pool=pool)
    else:
        run = partial(
            _run_tts,
            entry,
            sweep_id=sweep.id,
            upload=_uploader(settings),
            settings=settings,
            pool=pool,
        )
    queued = await queued_items(pool, sweep.id)
    sweep_log = logger.bind(
        provider=entry.provider,
        model=entry.model,
        dataset=sweep.dataset_id,
        sweep_id=sweep.id,
    )
    pending = [i for i in _items(kind, entry, manifest) if (i.sample_id, i.voice) in queued]
    for done, item in enumerate(pending):
        if loop.time() >= deadline:
            return False
        if loop.time() >= progress.next_at:
            progress.next_at = loop.time() + _PROGRESS_EVERY_S
            sweep_log.info(
                "sweep_progress",
                left=len(pending) - done,
                called=summary.called,
                failed=summary.failed,
                scored=summary.scored,
            )
        log = sweep_log.bind(sample_id=item.sample_id, voice=item.voice)
        output = await run(item, log=log)
        if output is None:
            continue
        summary.called += 1
        whisper = output.failed_at == "whisper"
        telemetry.record_sweep_item(
            kind=kind,
            provider="openai" if whisper else entry.provider,
            model="whisper-1" if whisper else entry.model,
            outcome="ours"
            if output.failed_at == "upload"
            else telemetry.outcome(output.error, status_code=output.status_code, ours=whisper),
        )
        if output.error is not None:
            summary.failed += 1
            if (
                output.failed_at != "upload"
                and classify_failure(output.status_code, output.error) in BENCHING_REASONS
            ):
                log.warning("sweep_stopped_on_dead_key", error=output.error)
                return True
            await record_failure(
                pool,
                sweep_id=sweep.id,
                sample_id=item.sample_id,
                voice=item.voice,
                error=output.error,
            )
            log.warning("sweep_item_failed", error=output.error)
            continue
        result_id = await store_result(
            pool,
            sweep_id=sweep.id,
            sample_id=item.sample_id,
            voice=item.voice,
            transcript=output.transcript,
            timings=output.timings,
            audio_uri=output.audio_uri,
        )
        if result_id is not None and output.transcript is not None:
            scores = []
            for metric, scorer in scorers.items():
                try:
                    score = await _score(metric, scorer, item.reference, output.transcript)
                except Exception:
                    log.exception("sweep_item_not_scored", metric=metric)
                else:
                    scores.append((result_id, score))
            if scores:
                await store_scores(pool, scores)
                summary.scored += 1
    if await complete_sweep(pool, sweep.id):
        summary.completed += 1
        sweep_log.info("sweep_completed", items=len(manifest.items))
    return True


async def _report_queued(
    kind: Kind,
    pool: Any,  # noqa: ANN401 — the connection pool
    model_ids: list[int],
    manifests: dict[str, Manifest],
) -> None:
    """Report what every current sweep of *kind* has queued, not just this run's models.

    Runs on the way out of every run, so it never raises over whatever ended the run.
    """
    try:
        current = [
            sweep.id
            for sweep in await unfinished_sweeps(pool, model_ids)
            if sweep.dataset_id in manifests
            and manifests[sweep.dataset_id].version == sweep.dataset_version
        ]
        telemetry.record_sweep_queued(kind=kind, queued=await queued_count(pool, current))
    except Exception:
        logger.warning("sweep_queue_not_reported", exc_info=True)


def _named(
    roster: list[RegisteredModel], only: frozenset[str], kind: Kind
) -> list[RegisteredModel]:
    """The models *only* names, with quality on or not and on a dedicated endpoint or not."""
    models = [m for m in roster if f"{m.provider}/{m.model}" in only]
    missing = only - {f"{m.provider}/{m.model}" for m in models}
    if missing:
        raise ValueError(f"--only matched no {kind} model: {sorted(missing)}")
    return models


async def run_sweeps(
    *,
    settings: Settings,
    kind: Kind,
    only: frozenset[str] | None = None,
    max_minutes: float,
) -> SweepSummary:
    """Open any missing sweeps for the shared *kind* models with quality on, then work on them.

    *only* names the models to sweep instead. A named model is swept even if it is on a
    dedicated endpoint or has quality off. Only the collected metrics are scored. A run
    that names no model first scores any stored transcript that lacks one of them at its
    scorer's version, unless another run is already doing that.
    """
    benchmark = Benchmark.STT if kind == "stt" else Benchmark.TTS
    datasets = SWEEP_STT_DATASETS if kind == "stt" else SWEEP_TTS_DATASETS
    summary = SweepSummary()
    loop = asyncio.get_running_loop()
    started = loop.time()
    deadline = started + max_minutes * 60
    async with lifespan_pool(settings) as pool, AsyncExitStack() as clients:
        records = [r for r in await RegistryStore(pool).list_models() if r.modality is benchmark]
        ids = {(r.provider, r.model): r.id for r in records}
        roster = [_registered(r) for r in records]
        models = (
            _named(roster, only, kind)
            if only
            else _scheduled([m for m in roster if m.collected and m.quality])
        )
        entries = {ids[(m.provider, m.model)]: m for m in models}
        manifests = {dataset_id: dataset_manifest(dataset_id) for dataset_id in datasets}
        summary.models = len(models)
        collected = {m.code for m in await MetricStore(pool).metrics() if m.collected}
        available = dict(_SCORERS)
        api_key = settings.typesafe_api_key
        if api_key is not None and Metric.JUDGE_JEV in collected:
            jev = await clients.enter_async_context(
                AsyncTypeSafeClient(api_key=api_key.get_secret_value())
            )
            available[Metric.JUDGE_JEV] = Scorer(
                JUDGEJEV_VERSION, partial(compute_judgejev, client=jev)
            )
        scorers = {metric: scorer for metric, scorer in available.items() if metric in collected}
        if only is None:
            async with model_claim(pool, f"sweep_rescore:{kind}") as claimed:
                if claimed:
                    await _rescore(kind, pool, manifests, scorers, deadline)
                else:
                    logger.info("sweep_rescore_skipped", kind=kind, reason="another run has it")
        summary.opened = await open_sweeps(
            pool,
            [
                (
                    model_id,
                    dataset_id,
                    manifest.version,
                    [(item.sample_id, item.voice) for item in _items(kind, entry, manifest)],
                )
                for model_id, entry in entries.items()
                for dataset_id, manifest in manifests.items()
            ],
        )

        providers = _get_stt_providers() if kind == "stt" else _get_tts_providers()
        try:
            by_claim: dict[str, list[Sweep]] = {}
            for sweep in await unfinished_sweeps(pool, list(entries)):
                if manifests[sweep.dataset_id].version != sweep.dataset_version:
                    continue
                entry = entries[sweep.model_id]
                key = model_lock_key(entry, providers.get(entry.provider))
                by_claim.setdefault(key, []).append(sweep)
            sweep_ids = [sweep.id for sweeps in by_claim.values() for sweep in sweeps]
            logger.info(
                "sweep_run_started",
                kind=kind,
                models=len(models),
                opened=summary.opened,
                sweeps=len(sweep_ids),
                queued=await queued_count(pool, sweep_ids),
                max_minutes=max_minutes,
            )
            progress = _Progress(next_at=loop.time() + _PROGRESS_EVERY_S)
            in_time = True
            for key, sweeps in by_claim.items():
                if not in_time:
                    break
                async with model_claim(pool, key) as claimed:
                    if not claimed:
                        logger.info("sweep_model_skipped", claim=key, reason="another run has it")
                        continue
                    for sweep in sweeps:
                        in_time = await _work_sweep(
                            kind,
                            entries[sweep.model_id],
                            sweep,
                            manifests[sweep.dataset_id],
                            settings=settings,
                            pool=pool,
                            deadline=deadline,
                            summary=summary,
                            progress=progress,
                            scorers=scorers,
                        )
                        if not in_time:
                            break
            logger.info(
                "sweep_run_finished",
                kind=kind,
                **asdict(summary),
                queued=await queued_count(pool, sweep_ids),
                duration_s=round(loop.time() - started, 1),
                stopped="finished" if in_time else "out_of_time",
            )
        finally:
            await _report_queued(kind, pool, [r.id for r in records], manifests)
            await _close_http_clients()
    return summary
