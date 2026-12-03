# Copyright 2026 The Coval Benchmarks Authors
# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: ANN401 -- provider registries and results are resolved lazily and typed Any.

"""What the latency probe and the sweep share for calling a provider on one item.

The provider registries are imported lazily via ``importlib.import_module`` and
resolved at call time, which lets tests patch ``sys.modules``.
"""

from __future__ import annotations

import importlib
import wave
from pathlib import Path
from typing import Any

_STT_TIMEOUT_S = 45
_TTS_TIMEOUT_S = 60
# Stable contract — matched by the reason classifier and the alerting log metric.
# Mirrors _SILENT_FAILURE_PREFIX in providers/tts/_common.py.
_STT_SILENT_FAILURE = "provider closed the stream without sending a transcript or an error"

_MAX_ERROR_LEN = 4000  # truncate error messages stored in DB (Postgres text is unbounded
# but huge stack traces choke log pipelines)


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


def _get_stt_providers() -> dict[str, Any]:
    """Resolve the STT provider registry at call time (lazy import)."""
    mod = importlib.import_module("coval_bench.providers.stt")
    return mod.STT_PROVIDERS


def _get_tts_providers() -> dict[str, Any]:
    """Resolve the TTS provider registry at call time (lazy import)."""
    mod = importlib.import_module("coval_bench.providers.tts")
    return mod.TTS_PROVIDERS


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
