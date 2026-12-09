# Copyright 2026 The Coval Benchmarks Authors
# SPDX-License-Identifier: Apache-2.0

"""Latency probe: the same short input to every model with latency on, once per tick.

Unlike a benchmark run this scores nothing. It makes one provider call per
model, with no retry, and stores the timings (or the failure) in
``probe_results``. A failed call is a data point, not something to hide.

Models are probed one at a time, each under its model lock, so nothing on our
side competes with the call being timed.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, Literal

import structlog

from coval_bench import telemetry
from coval_bench.arena.provider_health import classify_failure
from coval_bench.datasets.loader import load_stt_dataset
from coval_bench.db.conn import lifespan_pool
from coval_bench.db.model_lock import model_lock, model_lock_key
from coval_bench.db.probe_store import ProbeResult, insert_probe_result
from coval_bench.db.registry_store import fetch_models_with_ids
from coval_bench.metrics import compute_ttfs
from coval_bench.providers._http_session import close_all as _close_http_clients
from coval_bench.registries import METRIC_EXCLUSIONS, Benchmark, Metric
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

if TYPE_CHECKING:
    from coval_bench.config import Settings
    from coval_bench.providers.base import TTSResult
    from coval_bench.registries import RegisteredModel

logger = structlog.get_logger("coval_bench.latency_probe")

STT_PROBE_DATASET = "stt-probe-v1"
TTS_PROBE_TEXT = "That's one small step for man, one giant leap for mankind."

Origin = Literal["provider", "runner"]


def _current_tick(settings: Settings) -> datetime:
    period = settings.schedule_period_seconds
    epoch = int(datetime.now(tz=UTC).timestamp())
    return datetime.fromtimestamp(epoch - epoch % period, tz=UTC)


def _ttfa_transport_gate(tts_result: TTSResult) -> str | None:
    """Why a TTFA is not comparable to the warm HTTP/2 cohort, or None when it is."""
    if tts_result.http_version is not None and tts_result.http_version != "HTTP/2":
        return _truncate(
            f"TTFA measured over {tts_result.http_version}; not comparable "
            "(no HTTP/2 multiplexing, TTFA reabsorbs TCP+TLS)"
        )
    if tts_result.connection_reused is False:
        return _truncate(
            "TTFA measured over a cold connection; not comparable (TTFA reabsorbs TCP+TLS)"
        )
    return None


async def _warmup(models: list[RegisteredModel], settings: Settings) -> None:
    """Run ``Provider.warmup()`` once for each selected model's provider."""
    stt_providers = _get_stt_providers()
    tts_providers = _get_tts_providers()
    classes: set[Any] = set()
    for entry in models:
        registry = stt_providers if entry.benchmark is Benchmark.STT else tts_providers
        cls = registry.get(entry.provider)
        if cls is not None:
            classes.add(cls)
    if not classes:
        return

    ordered = list(classes)
    outcomes = await asyncio.gather(
        *(cls.warmup(settings=settings) for cls in ordered), return_exceptions=True
    )
    for cls, outcome in zip(ordered, outcomes, strict=False):
        if isinstance(outcome, BaseException):
            logger.warning("probe_warmup_failed", provider=cls.__name__, exc_info=outcome)


@dataclass(frozen=True)
class ProbeSummary:
    scheduled_at: datetime
    probed: int
    stored: int
    failed: int
    skipped: int
    errored: int


def _origin(error: str | None, status_code: int | None = None) -> Origin:
    """A bad key, spent credits or a rate limit is our problem, not the provider's."""
    return "runner" if classify_failure(status_code, error) is not None else "provider"


async def _call(
    build: Callable[[], Any],
    request: Callable[[Any], Awaitable[Any]],
    timeout_s: float,
) -> tuple[Any | None, str | None, Origin | None]:
    """One provider call with no retry: (result, error, origin)."""
    try:
        provider = build()
    except Exception as exc:
        return None, _truncate(str(exc) or type(exc).__name__), "runner"
    deadline = asyncio.timeout(timeout_s)
    try:
        async with deadline:
            result = await request(provider)
    except Exception as exc:
        if deadline.expired():
            return None, f"timed out after {timeout_s}s", "provider"
        error = _truncate(str(exc) or type(exc).__name__)
        return None, error, _origin(error)
    return result, None, None


def _excluded(entry: RegisteredModel, metric: Metric) -> bool:
    return (entry.provider, entry.model) in METRIC_EXCLUSIONS[metric]


def _to_ms(seconds: float | None) -> float | None:
    return None if seconds is None else seconds * 1000.0


async def _probe_stt(
    entry: RegisteredModel,
    item: Any,  # noqa: ANN401 — DatasetItem
    *,
    model_id: int,
    settings: Settings,
    scheduled_at: datetime,
) -> ProbeResult:
    provider_cls = _get_stt_providers().get(entry.provider)
    pcm, _ = _trim_to_speech_end(
        _read_pcm16(item.path), item.duration_sec, item.speech_end_offset_ms
    )

    def row(sent_at: datetime, **fields: Any) -> ProbeResult:  # noqa: ANN401
        return ProbeResult(
            model_id=model_id,
            scheduled_at=scheduled_at,
            sent_at=sent_at,
            **fields,
        )

    if provider_cls is None:
        return row(datetime.now(UTC), error="unknown STT provider", failure_origin="runner")

    sent_at = datetime.now(UTC)
    result, error, origin = await _call(
        lambda: provider_cls(settings, entry.model),
        lambda provider: provider.measure_ttft(pcm, 1, 2, 16000, 0.1),
        _STT_TIMEOUT_S,
    )
    if result is not None:
        error = result.error or _stt_silent_failure(result)
        origin = _origin(error) if error else None
    if result is None or error is not None:
        return row(sent_at, error=error or "no result", failure_origin=origin or "provider")

    measured: dict[str, float | None] = {}
    if not _excluded(entry, Metric.TTFT):
        measured["ttft_ms"] = _to_ms(result.ttft_seconds)
    offset_ms = item.speech_end_offset_ms
    if not _excluded(entry, Metric.TTFS) and offset_ms is not None:
        final = result.audio_to_final_seconds
        measured["ttfs_ms"] = (
            None if final is None else compute_ttfs(final, offset_ms / 1000.0) * 1000.0
        )
    missing = [
        name.removesuffix("_ms").upper() for name, value in measured.items() if value is None
    ]
    if missing:
        return row(
            sent_at,
            **measured,
            error=f"no {' or '.join(missing)} produced",
            failure_origin="provider",
        )
    return row(sent_at, **measured)


async def _probe_tts(
    entry: RegisteredModel,
    *,
    model_id: int,
    settings: Settings,
    scheduled_at: datetime,
) -> ProbeResult:
    provider_cls = _get_tts_providers().get(entry.provider)
    voice = entry.voices[0].id if entry.voices else entry.voice

    def row(sent_at: datetime, **fields: Any) -> ProbeResult:  # noqa: ANN401
        return ProbeResult(
            model_id=model_id,
            voice=voice,
            scheduled_at=scheduled_at,
            sent_at=sent_at,
            **fields,
        )

    if provider_cls is None:
        return row(datetime.now(UTC), error="unknown TTS provider", failure_origin="runner")

    sent_at = datetime.now(UTC)
    result, error, origin = await _call(
        lambda: provider_cls(settings=settings, model=entry.model, voice=voice),
        lambda provider: provider.synthesize(TTS_PROBE_TEXT),
        _TTS_TIMEOUT_S,
    )
    if result is not None:
        if result.audio_path is not None:
            result.audio_path.unlink(missing_ok=True)
        if result.error:
            error, origin = result.error, _origin(result.error, result.status_code)
        elif result.ttfa_ms is None:
            error, origin = "no TTFA produced", "provider"
        else:
            error = _ttfa_transport_gate(result)
            origin = "runner" if error else None
    if result is None or error is not None:
        return row(
            sent_at,
            error=error or "no result",
            failure_origin=origin or "provider",
            status_code=result.status_code if result is not None else None,
        )
    return row(
        sent_at,
        ttfa_ms=result.ttfa_ms,
        ttfa_leading_silence_ms=_leading_silence(result.ttfa_ms, result.leading_silence_ms),
    )


def _leading_silence(ttfa_ms: float, silence_ms: float | None) -> float | None:
    """The leading silence to store with *ttfa_ms*, or None when it can't be part of it."""
    if silence_ms is None or not 0 <= silence_ms <= ttfa_ms:
        return None
    return silence_ms


async def run_latency_probes(
    *,
    settings: Settings,
    kind: Literal["stt", "tts"],
    only: frozenset[str] | None = None,
) -> ProbeSummary:
    """Probe every shared *kind* model with latency on once and store each outcome."""
    scheduled_at = _current_tick(settings)
    started = time.monotonic()
    stored = failed = skipped = errored = 0
    async with lifespan_pool(settings) as pool:
        benchmark = Benchmark.STT if kind == "stt" else Benchmark.TTS
        rows = [(i, m) for i, m in await fetch_models_with_ids(pool) if m.benchmark is benchmark]
        ids = {(m.provider, m.model): i for i, m in rows}
        models = _scheduled([m for _, m in rows if m.collected and m.latency])
        if only:
            models = [m for m in models if f"{m.provider}/{m.model}" in only]
            missing = only - {f"{m.provider}/{m.model}" for m in models}
            if missing:
                raise ValueError(
                    f"--only matched no {kind} model with latency on: {sorted(missing)}"
                )
        item = (
            load_stt_dataset(STT_PROBE_DATASET, settings=settings, sample_size=1).items[0]
            if kind == "stt" and models
            else None
        )

        providers = _get_stt_providers() if kind == "stt" else _get_tts_providers()
        lock_wait_s = _STT_TIMEOUT_S if kind == "stt" else _TTS_TIMEOUT_S

        async def probe(entry: RegisteredModel) -> ProbeResult:
            model_id = ids[(entry.provider, entry.model)]
            if kind == "stt":
                return await _probe_stt(
                    entry, item, model_id=model_id, settings=settings, scheduled_at=scheduled_at
                )
            return await _probe_tts(
                entry, model_id=model_id, settings=settings, scheduled_at=scheduled_at
            )

        logger.info(
            "latency_probe_run_started",
            kind=kind,
            models=len(models),
            scheduled_at=scheduled_at.isoformat(),
        )
        try:
            await _warmup(models, settings)
            for entry in models:
                log = logger.bind(
                    benchmark=kind.upper(), provider=entry.provider, model=entry.model
                )
                key = model_lock_key(entry, providers.get(entry.provider))
                try:
                    async with model_lock(pool, key, timeout_s=lock_wait_s) as held:
                        result = await probe(entry) if held else None
                    if result is None:
                        skipped += 1
                        log.warning("latency_probe_skipped", reason="model is busy")
                        continue
                    was_stored = await insert_probe_result(pool, result)
                except Exception:
                    errored += 1
                    log.exception("latency_probe_errored")
                    continue
                if not was_stored:
                    skipped += 1
                    log.warning("latency_probe_skipped", reason="tick already has a row")
                    continue
                stored += 1
                failed += result.error is not None
                telemetry.record_probe(
                    kind=kind,
                    provider=entry.provider,
                    model=entry.model,
                    outcome=telemetry.outcome(
                        result.error,
                        status_code=result.status_code,
                        ours=result.failure_origin == "runner",
                    ),
                )
                log.info(
                    "latency_probe",
                    status=result.status,
                    ttft_ms=result.ttft_ms,
                    ttfs_ms=result.ttfs_ms,
                    ttfa_ms=result.ttfa_ms,
                    error=result.error,
                    failure_origin=result.failure_origin,
                )
        finally:
            await _close_http_clients()
    logger.info(
        "latency_probe_run_finished",
        kind=kind,
        scheduled_at=scheduled_at.isoformat(),
        probed=len(models),
        stored=stored,
        failed=failed,
        skipped=skipped,
        errored=errored,
        duration_s=round(time.monotonic() - started, 1),
    )
    return ProbeSummary(
        scheduled_at=scheduled_at,
        probed=len(models),
        stored=stored,
        failed=failed,
        skipped=skipped,
        errored=errored,
    )
