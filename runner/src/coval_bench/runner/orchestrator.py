# Copyright 2026 The Coval Benchmarks Authors
# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: ANN401 -- lazy runtime collaborators intentionally use Any in this module.

"""Calling a model on one dataset item, and the helpers the probes and the sweep share.

``_run_stt_item`` and ``_run_tts_item`` make one provider call with a timeout, compute
the item's metrics and, given a writer, store them.

Sibling modules (providers, datasets, db, metrics) are imported lazily via
``importlib.import_module`` and resolved at call time, which lets tests patch
``sys.modules``. ``coval_bench.registries`` is dependency-light and imported eagerly.

TTS audio files are deleted in ``finally`` blocks; this module owns that cleanup,
not the provider.
"""

from __future__ import annotations

import asyncio
import importlib
import wave
from collections.abc import Awaitable, Callable, Hashable
from dataclasses import dataclass, field
from datetime import UTC, datetime  # noqa: UP017 — UTC alias requires 3.11+, target is 3.12
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import structlog

from coval_bench import telemetry
from coval_bench.datasets.suite import (
    DEFAULT_STT_DATASET,
)
from coval_bench.providers.base import Provider
from coval_bench.registries import (
    METRIC_EXCLUSIONS,
    METRIC_SPECS,
    Metric,
    RegisteredModel,
    Source,
)
from coval_bench.runner.gate import ModelGate
from coval_bench.runner.retry import with_retry

if TYPE_CHECKING:
    from coval_bench.config import Settings

logger = structlog.get_logger("coval_bench.runner")

_STT_TIMEOUT_S = 45
_TTS_TIMEOUT_S = 60
# Stable contract — matched by the reason classifier and the alerting log metric.
# Mirrors _SILENT_FAILURE_PREFIX in providers/tts/_common.py.
_STT_SILENT_FAILURE = "provider closed the stream without sending a transcript or an error"

_MAX_ERROR_LEN = 4000  # truncate error messages stored in DB (Postgres text is unbounded
# but huge stack traces choke log pipelines)


def _gate_key(entry: RegisteredModel, provider_cls: type[Provider] | None) -> Hashable:
    """One lock per model, or per provider when its class asks for a single connection."""
    # getattr: tests register bare callables as providers.
    if getattr(provider_cls, "_SINGLE_CONNECTION", False):
        return entry.provider
    return (entry.provider, entry.model)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _truncate(msg: str) -> str:
    """Truncate error messages to ``_MAX_ERROR_LEN`` chars."""
    return msg[:_MAX_ERROR_LEN]


def _metric_outcome(
    metric_value: float | None,
    item_error: str | None,
    metric_label: str,
    result_status: Any,  # noqa: ANN401 — ResultStatus enum, lazy-imported by callers
    *,
    missing_reason: str | None = None,
) -> tuple[Any, str | None]:
    """Decide ``(status, error)`` for a single result row.

    A provider that returns without raising can still have failed: it may set
    ``result.error`` or simply produce no measurement. The orchestrator used to
    stamp every returned row ``SUCCESS``; this restores honest labelling.

    Rules (in order):
    * an item-level provider error fails the row and carries the message;
    * otherwise a missing (``None``) metric fails just this row;
    * a present metric succeeds.
    """
    if item_error:
        return result_status.FAILED, _truncate(item_error)
    if metric_value is None:
        return result_status.FAILED, missing_reason or f"no {metric_label} produced"
    return result_status.SUCCESS, None


def _stt_silent_failure(result: Any) -> str | None:  # noqa: ANN401 — TranscriptionResult
    """Diagnostic when a provider returned nothing at all and reported no reason.

    The STT mirror of the TTS guard in ``providers/tts/_common.py``: every streaming
    provider reaches its return by falling out of the receive loop, so an error frame
    whose schema the integration failed to match leaves ``error`` unset and the row
    lands on a generic "no <METRIC> produced".

    Deliberately narrower than the TTS guard. A provider can deliver a final segment
    with empty text, which still yields a legitimate TTFT/AudioToFinal measurement —
    failing the item on an empty transcript alone would discard real latency data and
    shrink sample counts. So this fires only when nothing whatsoever was produced.
    """
    if result.complete_transcript or result.partial_transcripts:
        return None
    if result.ttft_seconds is not None or result.audio_to_final_seconds is not None:
        return None
    return _STT_SILENT_FAILURE


_FINALIZATION_DEFAULTS: dict[str, Any] = {
    "finalization_latency_seconds": None,
    "finalization_trigger": None,
    "final_audio_window_end_seconds": None,
    "finalization_warning_code": None,
    "finalization_timed_out": False,
}


def _finalization_events(result: Any) -> dict[str, Any]:  # noqa: ANN401 — TranscriptionResult
    if result is None:
        return dict(_FINALIZATION_DEFAULTS)
    return {name: getattr(result, name) for name in _FINALIZATION_DEFAULTS}


def _final_missing_reason(result: Any) -> str | None:  # noqa: ANN401 — TranscriptionResult
    if result is None or result.audio_to_final_seconds is not None:
        return None
    if result.finalization_warning_code:
        return f"finalization ignored: {result.finalization_warning_code}"
    if result.finalization_timed_out:
        return "finalization timed out"
    return None


def _log_item_failures(
    event: str,
    results: list[Any],
    logged_reasons: set[str],
    result_status: Any,  # noqa: ANN401 — ResultStatus enum, lazy-imported by callers
    *,
    provider: str,
    model: str,
    item: str | None,
) -> None:
    """Emit one per-item warning for FAILED rows nothing else logged.

    A failed item fans out to several FAILED rows, so this logs once, keyed by
    metric, not per row. *logged_reasons* carries messages already warned at
    their source (exceptions, metric crashes) so they are not logged twice.
    """
    reasons = {
        r.metric_type: r.error
        for r in results
        if r.status is result_status.FAILED
        and r.error is not None
        and r.error not in logged_reasons
    }
    if reasons:
        logger.warning(event, provider=provider, model=model, item=item, reasons=reasons)


def _record_item_metric(
    entry: RegisteredModel,
    results: list[Any],
    result_status: Any,  # noqa: ANN401 — ResultStatus enum, lazy-imported by callers
) -> None:
    """Count the item on ``benchmark_items``; a provider that produced no rows is not counted."""
    result = telemetry.item_result(results, result_status)
    if result is not None:
        telemetry.record_item(
            kind=str(entry.benchmark), provider=entry.provider, model=entry.model, result=result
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


def _get_stt_providers() -> dict[str, Any]:
    """Resolve the STT provider registry at call time (lazy import)."""
    mod = importlib.import_module("coval_bench.providers.stt")
    return mod.STT_PROVIDERS  # type: ignore[no-any-return]


def _get_tts_providers() -> dict[str, Any]:
    """Resolve the TTS provider registry at call time (lazy import)."""
    mod = importlib.import_module("coval_bench.providers.tts")
    return mod.TTS_PROVIDERS  # type: ignore[no-any-return]


def _get_db_symbols() -> tuple[Any, Any, Any, Any]:
    """Return (lifespan_pool, RunWriter, RunStatus, db.models) at call time."""
    conn_mod = importlib.import_module("coval_bench.db.conn")
    writer_mod = importlib.import_module("coval_bench.db.writer")
    models_mod = importlib.import_module("coval_bench.db.models")
    return (
        conn_mod.lifespan_pool,
        writer_mod.RunWriter,
        models_mod.RunStatus,
        models_mod,
    )


def _get_metrics() -> tuple[Any, Any]:
    """Return (compute_wer, compute_rtf) at call time."""
    mod = importlib.import_module("coval_bench.metrics")
    return mod.compute_wer, mod.compute_rtf


# ---------------------------------------------------------------------------
# STT coroutine builder
# ---------------------------------------------------------------------------


@dataclass
class _ItemRows:
    """Result rows for one provider × item, built with the same identity fields every time."""

    entry: RegisteredModel
    run_id: int
    benchmark: Any
    result_cls: Any
    result_status: Any
    voice: str | None = None
    results: list[Any] = field(default_factory=list)
    # Reasons already warned at their source; the per-item summary skips these.
    logged_reasons: set[str] = field(default_factory=set)

    def add(
        self,
        metric: Metric,
        value: float | None,
        *,
        status: Any,
        error: str | None = None,
        audio_filename: str | None = None,
        transcript: str | None = None,
        units: bool = True,
        **extra: Any,
    ) -> None:
        self.results.append(
            self.result_cls(
                run_id=self.run_id,
                provider=self.entry.provider,
                model=self.entry.model,
                voice=self.voice,
                benchmark=self.benchmark,
                metric_type=metric,
                metric_value=value,
                metric_units=METRIC_SPECS[metric].units if units else None,
                audio_filename=audio_filename,
                transcript=transcript,
                status=status,
                error=error,
                **extra,
            )
        )

    def add_measured(
        self,
        metric: Metric,
        value: float | None,
        item_error: str | None,
        *,
        status_from: float | None = None,
        missing_reason: str | None = None,
        audio_filename: str | None,
        transcript: str | None,
        log_event: str,
        log_key: str,
    ) -> Any:
        """Add a latency row whose status follows ``_metric_outcome``; returns the status.

        ``status_from`` lets a derived metric (RTF) take its outcome from the
        measurement it derives from instead of its own value.
        """
        status, error = _metric_outcome(
            value if status_from is None else status_from,
            item_error,
            metric,
            self.result_status,
            missing_reason=missing_reason,
        )
        self.add(
            metric,
            value,
            status=status,
            error=error,
            audio_filename=audio_filename,
            transcript=transcript,
        )
        if status is self.result_status.SUCCESS and value is not None:
            logger.debug(
                log_event,
                provider=self.entry.provider,
                model=self.entry.model,
                **{log_key: value},
            )
        return status

    def score_cer(self, reference: str, hypothesis: str, *, audio_filename: str | None) -> None:
        from coval_bench.metrics import compute_cer

        cer_result = compute_cer(reference, hypothesis)
        self.add(
            Metric.CHARACTER_ERROR_RATE,
            cer_result.cer_percentage,
            status=self.result_status.SUCCESS,
            audio_filename=audio_filename,
            transcript=hypothesis,
            cer_errors=cer_result.errors,
            cer_reference_chars=cer_result.reference_chars,
        )

    def score_wer(
        self,
        compute_wer: Any,
        reference: str,
        hypothesis: str,
        *,
        audio_filename: str | None,
        ok_event: str,
        failed_event: str,
    ) -> None:
        """One WER row. compute_wer is deterministic, so a crash is a real FAILED row."""
        try:
            wer_result = compute_wer(reference, hypothesis)
        except Exception as exc:
            self.logged_reasons.add(_truncate(str(exc)))
            logger.warning(
                failed_event, provider=self.entry.provider, model=self.entry.model, exc_info=exc
            )
            self.add(
                Metric.WER,
                None,
                status=self.result_status.FAILED,
                error=_truncate(str(exc)),
                audio_filename=audio_filename,
                transcript=hypothesis,
                units=False,
            )
            return
        self.add(
            Metric.WER,
            wer_result.wer_percentage,
            status=self.result_status.SUCCESS,
            audio_filename=audio_filename,
            transcript=hypothesis,
            **wer_result.error_counts,
        )
        logger.debug(
            ok_event,
            provider=self.entry.provider,
            model=self.entry.model,
            wer_percentage=wer_result.wer_percentage,
        )

    async def call_provider(
        self,
        kind: Literal["stt", "tts"],
        timeout_s: float,
        make_provider: Callable[[], Any],
        call: Callable[[Any], Awaitable[Any]],
        **log_fields: Any,
    ) -> tuple[Any, str | None]:
        """Build the provider and call it with timeout + retry. Returns (result, item_error).

        Construction sits inside the try so a config error (an unset endpoint URL,
        say) lands as error rows instead of vanishing into the gather.
        """
        try:
            provider = make_provider()
            async with asyncio.timeout(timeout_s):
                result = await with_retry(lambda: call(provider))
        except Exception as exc:
            item_error = _truncate(str(exc))
            self.logged_reasons.add(item_error)
            logger.warning(
                f"{kind}_provider_call_failed",
                provider=self.entry.provider,
                model=self.entry.model,
                exc_info=exc,
                **log_fields,
            )
            return None, item_error
        return result, None

    def finish(self, kind: Literal["stt", "tts"], item: str | None) -> list[Any]:
        _log_item_failures(
            f"{kind}_item_failed",
            self.results,
            self.logged_reasons,
            self.result_status,
            provider=self.entry.provider,
            model=self.entry.model,
            item=item,
        )
        _record_item_metric(self.entry, self.results, self.result_status)
        return self.results


def _item_rows(
    entry: RegisteredModel, run_id: int, kind: Literal["stt", "tts"], voice: str | None = None
) -> _ItemRows:
    _, _, _, models_mod = _get_db_symbols()
    return _ItemRows(
        entry=entry,
        run_id=run_id,
        benchmark=models_mod.Benchmark(kind.upper()),
        result_cls=models_mod.Result,
        result_status=models_mod.ResultStatus,
        voice=voice,
    )


async def _persist_item(
    *,
    writer: Any,
    artifact_client: Any,
    settings: Settings,
    capture_outcomes: list[Any] | None,
    **envelope: Any,
) -> Any:
    from coval_bench.runner.persistence import persist_capture, prepare_capture_envelope

    outcome = await persist_capture(
        writer=writer,
        storage_client=artifact_client,
        bucket=settings.benchmark_artifact_bucket,
        envelope=prepare_capture_envelope(**envelope),
    )
    if capture_outcomes is not None:
        capture_outcomes.append(outcome)
    return outcome


def _read_pcm16(audio_path: Path) -> bytes:
    """Frames only: a WAV header sent as PCM reads as a click that can derail provider VAD."""
    with wave.open(str(audio_path), "rb") as wav_file:
        fmt = (wav_file.getframerate(), wav_file.getnchannels(), wav_file.getsampwidth())
        if fmt != (16000, 1, 2):
            raise ValueError(f"{audio_path.name}: expected 16 kHz mono PCM16, got {fmt}")
        return wav_file.readframes(wav_file.getnframes())


def _trim_to_speech_end(
    audio_bytes: bytes, duration_sec: float, speech_end_offset_ms: object
) -> tuple[bytes, float]:
    """Cut trailing silence after the VAD speech end; the duration follows what was sent."""
    if not isinstance(speech_end_offset_ms, (int, float)):
        return audio_bytes, duration_sec
    trailing_ms = max(0.0, duration_sec * 1000.0 - speech_end_offset_ms)
    tail_bytes = int(round(trailing_ms / 1000.0 * 16000)) * 2
    if 0 < tail_bytes < len(audio_bytes):
        return audio_bytes[: len(audio_bytes) - tail_bytes], speech_end_offset_ms / 1000.0
    return audio_bytes, duration_sec


async def _run_stt_item(
    *,
    entry: RegisteredModel,
    item: Any,  # noqa: ANN401 — DatasetItem is a runtime-typed sibling-agent type
    run_id: int,
    gate: ModelGate,
    settings: Settings,
    writer: Any | None = None,  # noqa: ANN401 — RunWriter, lazy-imported in caller
    dataset_id: str | None = None,
    dataset_sha256: str = "",
    artifact_client: Any | None = None,
    capture_outcomes: list[Any] | None = None,
) -> list[Any]:
    """One STT provider × item: TTFT, AudioToFinal, TTFS, RTF, WER rows.

    With a *writer* the rows are persisted before returning, so a task that
    completes is stored even if the job is cancelled later.
    """
    stt_providers = _get_stt_providers()
    compute_wer, compute_rtf = _get_metrics()
    if writer is not None and artifact_client is None:
        raise RuntimeError("required STT capture is not initialized")
    rows = _item_rows(entry, run_id, "stt")
    provider_cls = stt_providers.get(entry.provider)

    async with gate.slot(_gate_key(entry, provider_cls)):
        if provider_cls is None:
            logger.warning("unknown_stt_provider", provider=entry.provider, model=entry.model)
            return []

        audio_path: Path = item.path
        transcript_ref: str = item.transcript
        speech_end_offset_ms = item.speech_end_offset_ms
        audio_bytes, duration_sec = _trim_to_speech_end(
            _read_pcm16(audio_path), item.duration_sec, speech_end_offset_ms
        )

        transcription_result, item_error = await rows.call_provider(
            "stt",
            _STT_TIMEOUT_S,
            lambda: provider_cls(settings, entry.model),
            # mono, PCM_16 = 2 bytes/sample, 16 kHz
            lambda provider: provider.measure_ttft(audio_bytes, 1, 2, 16000, 0.1),
            audio=str(audio_path),
        )
        item_error = item_error or (
            transcription_result.error if transcription_result is not None else None
        )
        if transcription_result is not None and item_error is None:
            item_error = _stt_silent_failure(transcription_result)
        ttft_seconds = transcription_result.ttft_seconds if transcription_result else None
        audio_to_final = (
            transcription_result.audio_to_final_seconds if transcription_result else None
        )
        complete_transcript = (
            transcription_result.complete_transcript if transcription_result else None
        )
        final_missing_reason = _final_missing_reason(transcription_result)
        excluded = {
            m
            for m in (Metric.TTFT, Metric.TTFS)
            if (entry.provider, entry.model) in METRIC_EXCLUSIONS[m]
        }

        if Metric.TTFT not in excluded:
            rows.add_measured(
                Metric.TTFT,
                ttft_seconds,
                item_error,
                log_event="stt_ttft",
                log_key="ttft_seconds",
                audio_filename=audio_path.name,
                transcript=complete_transcript,
            )
        rows.add_measured(
            Metric.AUDIO_TO_FINAL,
            audio_to_final,
            item_error,
            missing_reason=final_missing_reason,
            log_event="stt_audio_to_final",
            log_key="audio_to_final_seconds",
            audio_filename=audio_path.name,
            transcript=complete_transcript,
        )

        # TTFS: time-to-final from VAD end-of-speech, the headline metric. A missing offset
        # fails the row; an early final (ahead of the anchor) clamps to 0 in compute_ttfs.
        ttfs_value: float | None = None
        ttfs_calc_error: str | None = None
        if audio_to_final is not None and isinstance(speech_end_offset_ms, (int, float)):
            try:
                compute_ttfs = importlib.import_module("coval_bench.metrics").compute_ttfs
                ttfs_value = compute_ttfs(audio_to_final, speech_end_offset_ms / 1000.0)
            except Exception as exc:
                ttfs_calc_error = str(exc)
                rows.logged_reasons.add(_truncate(ttfs_calc_error))
                logger.warning(
                    "ttfs_computation_failed",
                    provider=entry.provider,
                    model=entry.model,
                    exc_info=exc,
                )
        if Metric.TTFS not in excluded:
            rows.add_measured(
                Metric.TTFS,
                ttfs_value,
                item_error or ttfs_calc_error,
                missing_reason=final_missing_reason,
                log_event="stt_ttfs",
                log_key="ttfs_seconds",
                audio_filename=audio_path.name,
                transcript=complete_transcript,
            )

        # RTF derives from AudioToFinal, so its status tracks whether a final arrived. A
        # present final with an uncomputable RTF (zero duration) stays a null-valued success.
        rtf_value: float | None = None
        if audio_to_final is not None and duration_sec > 0:
            try:
                rtf_value = compute_rtf(audio_to_final, duration_sec)
            except Exception as exc:
                logger.warning(
                    "rtf_computation_failed",
                    provider=entry.provider,
                    model=entry.model,
                    exc_info=exc,
                )
        rows.add_measured(
            Metric.RTF,
            rtf_value,
            item_error,
            status_from=audio_to_final,
            missing_reason=final_missing_reason,
            log_event="stt_rtf",
            log_key="rtf",
            audio_filename=audio_path.name,
            transcript=complete_transcript,
        )

        # WER only with ground truth and a clean stream: never score a transcript
        # salvaged from a failed run.
        if transcript_ref and complete_transcript is not None and item_error is None:
            rows.score_wer(
                compute_wer,
                transcript_ref,
                complete_transcript,
                audio_filename=audio_path.name,
                ok_event="stt_wer",
                failed_event="wer_computation_failed",
            )
            rows.score_cer(transcript_ref, complete_transcript, audio_filename=audio_path.name)

    results = rows.finish("stt", audio_path.name)
    if writer is not None and artifact_client is not None:
        await _persist_item(
            writer=writer,
            artifact_client=artifact_client,
            settings=settings,
            capture_outcomes=capture_outcomes,
            run_id=run_id,
            dataset_id=dataset_id or settings.dataset_id or DEFAULT_STT_DATASET,
            dataset_sha256=dataset_sha256,
            sample_id=item.sample_id or audio_path.name,
            entry=entry,
            benchmark=rows.benchmark,
            results=results,
            provider_error=item_error,
            captured_at=datetime.now(UTC),
            transcript=complete_transcript,
            timing_events={
                "ttft_seconds": ttft_seconds,
                "audio_to_final_seconds": audio_to_final,
                "speech_end_offset_ms": speech_end_offset_ms,
                "effective_duration_sec": duration_sec,
                **_finalization_events(transcription_result),
            },
        )
    return results


# ---------------------------------------------------------------------------
# TTS coroutine builder
# ---------------------------------------------------------------------------


def _ttfa_transport_gate(tts_result: Any) -> str | None:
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


async def _run_tts_item(
    *,
    entry: RegisteredModel,
    item: Any,  # noqa: ANN401 — TTSDatasetItem is a runtime-typed sibling-agent type
    run_id: int,
    gate: ModelGate,
    settings: Settings,
    voice: str | None = None,
    writer: Any | None = None,  # noqa: ANN401 — RunWriter, lazy-imported in caller
    dataset_id: str = "tts-v1",
    dataset_sha256: str = "",
    artifact_client: Any | None = None,
    capture_outcomes: list[Any] | None = None,
) -> list[Any]:
    """One TTS provider × item: TTFA (plus its components) and Whisper-scored WER rows.

    *voice* overrides the entry's pinned voice for the balanced split. With a
    *writer* the rows are persisted before returning, as for STT.
    """
    voice = voice if voice is not None else entry.voice
    tts_providers = _get_tts_providers()
    compute_wer, _ = _get_metrics()
    if writer is not None and artifact_client is None:
        raise RuntimeError("required TTS capture is not initialized")
    rows = _item_rows(entry, run_id, "tts", voice)
    ResultStatus = rows.result_status
    audio_path: Path | None = None
    capture_outcome: Any | None = None
    provider_cls = tts_providers.get(entry.provider)

    async with gate.slot(_gate_key(entry, provider_cls)):
        if provider_cls is None:
            logger.warning("unknown_tts_provider", provider=entry.provider, model=entry.model)
            return []

        transcript: str = item.transcript
        tts_result, item_error = await rows.call_provider(
            "tts",
            _TTS_TIMEOUT_S,
            lambda: provider_cls(settings=settings, model=entry.model, voice=voice),
            lambda provider: provider.synthesize(transcript),
        )
        if tts_result is not None:
            audio_path = tts_result.audio_path
        # One failure model: a raised exception or a provider-reported error fails the
        # TTFA row and suppresses WER scoring.
        item_error = item_error or (tts_result.error if tts_result is not None else None)
        ttfa_ms = tts_result.ttfa_ms if tts_result else None

        try:
            ttfa_status, ttfa_error = _metric_outcome(
                ttfa_ms, item_error, Metric.TTFA, ResultStatus
            )
            ttfa_value = ttfa_ms
            # A measurement over HTTP/1.1 or a cold socket becomes a null-valued success:
            # excluded from aggregation, not a failure. Only a would-be SUCCESS is overridden.
            if ttfa_status is ResultStatus.SUCCESS and tts_result is not None:
                gate_reason = _ttfa_transport_gate(tts_result)
                if gate_reason is not None:
                    ttfa_error, ttfa_value = gate_reason, None
            rows.add(
                Metric.TTFA,
                ttfa_value,
                status=ttfa_status,
                error=ttfa_error,
                audio_filename=audio_path.name if audio_path else None,
                transcript=transcript,
            )

            # Component rows only for a successful TTFA with a known split, so the two
            # always sum back to the TTFA row. A failed, nulled, or arrival-only TTFA
            # writes neither.
            leading_silence_ms = tts_result.leading_silence_ms if tts_result else None
            if (
                ttfa_status is ResultStatus.SUCCESS
                and ttfa_value is not None
                and leading_silence_ms is not None
            ):
                for component, value in (
                    (Metric.TTFA_ROUNDTRIP, ttfa_value - leading_silence_ms),
                    (Metric.TTFA_LEADING_SILENCE, leading_silence_ms),
                ):
                    rows.add(component, value, status=ResultStatus.SUCCESS, transcript=transcript)

            # WER via Whisper on the synthesized audio. Whisper is our instrument, not the
            # provider under test: a transcription failure is logged and skipped so a
            # Whisper outage doesn't drag the provider's run to PARTIAL.
            whisper_transcript: str | None = None
            if item_error is None and audio_path is not None and audio_path.exists():
                try:
                    whisper_transcript = await _transcribe_with_whisper(audio_path, settings)
                except Exception as exc:
                    logger.warning(
                        "tts_wer_transcription_failed",
                        provider=entry.provider,
                        model=entry.model,
                        exc_info=exc,
                    )
                if whisper_transcript is not None:
                    rows.score_wer(
                        compute_wer,
                        item.spoken_reference or transcript,
                        whisper_transcript,
                        audio_filename=audio_path.name,
                        ok_event="tts_wer",
                        failed_event="tts_wer_computation_failed",
                    )
                    rows.score_cer(
                        item.spoken_reference or transcript,
                        whisper_transcript,
                        audio_filename=audio_path.name,
                    )
            if writer is not None and artifact_client is not None:
                from coval_bench.observation_artifacts import snapshot_generated_audio

                capture_outcome = await _persist_item(
                    writer=writer,
                    artifact_client=artifact_client,
                    settings=settings,
                    capture_outcomes=capture_outcomes,
                    run_id=run_id,
                    dataset_id=dataset_id,
                    dataset_sha256=dataset_sha256,
                    sample_id=item.testcase_id,
                    entry=entry,
                    benchmark=rows.benchmark,
                    results=rows.results,
                    provider_error=item_error,
                    captured_at=datetime.now(UTC),
                    voice=voice,
                    transcript=whisper_transcript,
                    timing_events={"ttfa_ms": ttfa_ms},
                    audio_snapshot=(
                        snapshot_generated_audio(audio_path) if audio_path is not None else None
                    ),
                    transport_protocol=tts_result.http_version if tts_result else None,
                    submit_to_headers_ms=tts_result.submit_to_headers_ms if tts_result else None,
                )
        finally:
            # This module owns audio cleanup, not the provider.
            safe_cleanup = str(capture_outcome) in {"completed", "pending"}
            if audio_path is not None and audio_path.exists() and (writer is None or safe_cleanup):
                try:
                    audio_path.unlink()
                except OSError as exc:
                    logger.warning(
                        "tts_audio_file_delete_failed", path=str(audio_path), exc_info=exc
                    )

    return rows.finish("tts", item.testcase_id)


# ---------------------------------------------------------------------------
# Model selection
# ---------------------------------------------------------------------------


def _current_tick(settings: Settings) -> datetime:
    period = settings.schedule_period_seconds
    epoch = int(datetime.now(tz=UTC).timestamp())
    return datetime.fromtimestamp(epoch - epoch % period, tz=UTC)


def _runs_daily(entry: RegisteredModel) -> bool:
    """Dedicated endpoints run daily; so do Guava's shared ones, at Guava's request."""
    return entry.source is Source.DEDICATED_INFERENCE or entry.provider == "guava"


def _select_models(
    stt_matrix: list[RegisteredModel],
    tts_matrix: list[RegisteredModel],
    *,
    source: Literal["shared", "dedicated"],
    benchmark_kind: Literal["stt", "tts", "both"],
    only: frozenset[str] | None,
) -> tuple[list[RegisteredModel], list[RegisteredModel]]:
    """The collected models this run owns. Published or not, they all run; only the
    API hides unpublished ones."""
    dedicated = source == "dedicated"
    enabled_stt = [e for e in stt_matrix if e.collected and _runs_daily(e) == dedicated]
    enabled_tts = [e for e in tts_matrix if e.collected and _runs_daily(e) == dedicated]
    if not only:
        return enabled_stt, enabled_tts
    enabled_stt = [e for e in enabled_stt if f"{e.provider}/{e.model}" in only]
    enabled_tts = [e for e in enabled_tts if f"{e.provider}/{e.model}" in only]
    in_run = (enabled_stt if benchmark_kind in ("stt", "both") else []) + (
        enabled_tts if benchmark_kind in ("tts", "both") else []
    )
    missing = only - {f"{e.provider}/{e.model}" for e in in_run}
    if missing:
        raise ValueError(
            f"--only matched no model collected for a {source} {benchmark_kind} run: "
            f"{sorted(missing)}"
        )
    return enabled_stt, enabled_tts
