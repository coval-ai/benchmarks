# Copyright 2026 The Coval Benchmarks Authors
# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: ANN401 -- lazy runtime collaborators intentionally use Any in this module.

"""Helpers the latency probe and the sweep share.

Sibling modules (providers, datasets, db, metrics) are imported lazily via
``importlib.import_module`` and resolved at call time, which lets tests patch
``sys.modules``. ``coval_bench.registries`` is dependency-light and imported eagerly.

TTS audio files are deleted in ``finally`` blocks; this module owns that cleanup,
not the provider.
"""

from __future__ import annotations

import importlib
import wave
from datetime import UTC, datetime  # noqa: UP017 — UTC alias requires 3.11+, target is 3.12
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from coval_bench.registries import (
    RegisteredModel,
    Source,
)
from coval_bench.runner.retry import with_retry

if TYPE_CHECKING:
    from coval_bench.config import Settings


_STT_TIMEOUT_S = 45
_TTS_TIMEOUT_S = 60
# Stable contract — matched by the reason classifier and the alerting log metric.
# Mirrors _SILENT_FAILURE_PREFIX in providers/tts/_common.py.
_STT_SILENT_FAILURE = "provider closed the stream without sending a transcript or an error"

_MAX_ERROR_LEN = 4000  # truncate error messages stored in DB (Postgres text is unbounded
# but huge stack traces choke log pipelines)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _truncate(msg: str) -> str:
    """Truncate error messages to ``_MAX_ERROR_LEN`` chars."""
    return msg[:_MAX_ERROR_LEN]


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


# ---------------------------------------------------------------------------
# STT coroutine builder
# ---------------------------------------------------------------------------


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
