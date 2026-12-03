# Copyright 2026 The Coval Benchmarks Authors
# SPDX-License-Identifier: Apache-2.0


from __future__ import annotations

import wave
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import httpx2
import openai
import pytest
from psycopg_pool import PoolTimeout
from pydantic import SecretStr
from structlog.testing import capture_logs

from coval_bench.config import Settings
from coval_bench.db.models import Benchmark, ResultStatus
from coval_bench.providers.base import TranscriptionResult
from coval_bench.registries import RegisteredModel, Source
from coval_bench.runner.gate import ModelGate
from coval_bench.runner.orchestrator import (
    _gate_key,
    _run_stt_item,
    _stt_silent_failure,
    _transcribe_with_whisper,
)
from coval_bench.runner.retry import with_retry

# ---------------------------------------------------------------------------
# Shared test settings
# ---------------------------------------------------------------------------

_TEST_SETTINGS = Settings(
    dataset_id="stt-v1",
    openai_api_key=SecretStr("sk-test"),
    deepgram_api_key=SecretStr("dg-test"),
    posthog_disabled=True,
    benchmark_artifact_bucket="test-artifacts",
)


# ---------------------------------------------------------------------------
# Stub factories
# ---------------------------------------------------------------------------


def _stt_entry(
    provider: str,
    model: str,
    *,
    active: bool = True,
    source: Source = Source.OFFICIAL_API,
) -> RegisteredModel:
    return RegisteredModel(
        benchmark=Benchmark.STT,
        provider=provider,
        model=model,
        source=source,
        collected=active,
        visibility="public",
    )


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def audio_file(tmp_path: Path) -> Path:
    """Tiny valid 16 kHz mono PCM16 WAV."""
    f = tmp_path / "0001.wav"
    with wave.open(str(f), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(b"\x00" * 1024)
    return f


@pytest.fixture
def settings() -> Settings:
    return _TEST_SETTINGS


# ---------------------------------------------------------------------------
# Retries
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_retry_succeeds_on_third_attempt() -> None:
    """with_retry calls fn 3 times (fails twice, succeeds 3rd)."""
    call_count = 0

    async def flaky() -> str:
        nonlocal call_count
        call_count += 1
        if call_count < 3:
            raise TimeoutError  # asyncio.TimeoutError is an alias for builtin TimeoutError
        return "ok"

    result = await with_retry(
        flaky,
        max_attempts=3,
        base_delay_s=0.0,
        max_delay_s=0.0,
    )
    assert result == "ok"
    assert call_count == 3


@pytest.mark.asyncio
async def test_retry_exhausted() -> None:
    """with_retry exhausts 3 attempts then re-raises."""
    call_count = 0

    async def always_fails() -> str:
        nonlocal call_count
        call_count += 1
        raise TimeoutError("timeout")

    with pytest.raises(TimeoutError):
        await with_retry(
            always_fails,
            max_attempts=3,
            base_delay_s=0.0,
            max_delay_s=0.0,
        )

    assert call_count == 3


@pytest.mark.asyncio
async def test_retry_telemetry_captures_diagnostics_and_ignores_callback_errors() -> None:
    calls = 0

    async def flaky() -> None:
        nonlocal calls
        calls += 1
        raise PoolTimeout("busy")

    def diagnostics() -> dict[str, object]:
        if calls == 1:
            raise RuntimeError("diagnostics unavailable")
        return {"pool_available": 2, "pool_timeout_ms": 30_000}

    with capture_logs() as logs, pytest.raises(PoolTimeout):
        await with_retry(
            flaky,
            max_attempts=2,
            base_delay_s=0,
            max_delay_s=0,
            retry_on=(PoolTimeout,),
            retry_state=diagnostics,
        )
    assert calls == 2
    assert [record["event"] for record in logs] == ["provider_call_retry", "retry_exhausted"]
    for record in logs:
        assert record["exception_type"] == "PoolTimeout"
        assert isinstance(record["attempt_elapsed_ms"], int)
        assert "state_before" in record and "state_after" in record
    assert logs[1]["state_after"] == {"pool_available": 2, "pool_timeout_ms": 30_000}


# ---------------------------------------------------------------------------
# STT silent failures
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "result",
    [
        TranscriptionResult(provider="deepgram", ttft_seconds=0.4),
        TranscriptionResult(provider="deepgram", audio_to_final_seconds=1.2),
        TranscriptionResult(provider="deepgram", complete_transcript="hello"),
    ],
)
def test_stt_silent_failure_ignores_a_result_that_produced_something(
    result: TranscriptionResult,
) -> None:
    """Any real measurement means the item is not a silent failure.

    Deliberately narrow: a provider can send a final segment with empty text, which
    still yields a valid TTFT/AudioToFinal. Failing the item on an empty transcript
    alone would discard real latency data and shrink sample counts.
    """
    assert _stt_silent_failure(result) is None


def test_stt_silent_failure_ignores_partials_only() -> None:
    """Partial transcripts arrived, so the stream was not silent."""
    result = TranscriptionResult(provider="together", partial_transcripts=["par"])

    assert _stt_silent_failure(result) is None


@pytest.mark.asyncio
async def test_stt_missing_endpoint_url_yields_error_rows(
    audio_file: Path, settings: Settings
) -> None:
    """A provider config hole must land as FAILED rows, not vanish into the gather."""
    from types import SimpleNamespace

    entry = RegisteredModel(
        benchmark=Benchmark.STT,
        provider="baseten",
        model="qwen3-asr-1.7b",
        source=Source.DEDICATED_INFERENCE,
        collected=True,
        visibility="partner",
    )
    item = SimpleNamespace(
        path=audio_file,
        transcript="hello",
        duration_sec=0.032,
        speech_end_offset_ms=None,
        sample_id=None,
    )
    cfg = settings.model_copy(
        update={"baseten_api_key": SecretStr("test-key"), "baseten_qwen_asr_url": None}
    )

    rows = await _run_stt_item(
        entry=entry, item=item, run_id=0, gate=ModelGate(1), settings=cfg, writer=None
    )

    assert rows
    assert all(r.status is ResultStatus.FAILED for r in rows)
    assert "baseten_qwen_asr_url is required" in (rows[0].error or "")


# ---------------------------------------------------------------------------
# _transcribe_with_whisper — transient 404 retry
# ---------------------------------------------------------------------------


def _whisper_404() -> openai.NotFoundError:
    request = httpx2.Request("POST", "https://api.openai.com/v1/audio/transcriptions")
    return openai.NotFoundError(
        "Invalid URL", response=httpx2.Response(404, request=request), body=None
    )


def _whisper_client(*outcomes: Any) -> MagicMock:
    client = MagicMock()
    client.audio.transcriptions.create = AsyncMock(side_effect=list(outcomes))
    return client


@pytest.mark.asyncio
async def test_transcribe_retries_transient_404(tmp_path: Path) -> None:
    """A single gateway 404 is retried and the second attempt's text is returned."""
    audio = tmp_path / "clip.wav"
    audio.write_bytes(b"RIFF")
    client = _whisper_client(_whisper_404(), MagicMock(text="hello world"))

    with (
        patch("openai.AsyncOpenAI", return_value=client),
        patch("coval_bench.runner.retry.asyncio.sleep", AsyncMock()),
    ):
        assert await _transcribe_with_whisper(audio, _TEST_SETTINGS) == "hello world"
    assert client.audio.transcriptions.create.await_count == 2


@pytest.mark.asyncio
async def test_transcribe_raises_after_second_404(tmp_path: Path) -> None:
    """The retry is single-shot: a second 404 propagates to the caller."""
    audio = tmp_path / "clip.wav"
    audio.write_bytes(b"RIFF")
    client = _whisper_client(_whisper_404(), _whisper_404())

    with (
        patch("openai.AsyncOpenAI", return_value=client),
        patch("coval_bench.runner.retry.asyncio.sleep", AsyncMock()),
        pytest.raises(openai.NotFoundError),
    ):
        await _transcribe_with_whisper(audio, _TEST_SETTINGS)
    assert client.audio.transcriptions.create.await_count == 2


@pytest.mark.asyncio
async def test_transcribe_does_not_retry_other_errors(tmp_path: Path) -> None:
    """Only the transient 404 is retried; anything else propagates immediately."""
    audio = tmp_path / "clip.wav"
    audio.write_bytes(b"RIFF")
    client = _whisper_client(RuntimeError("boom"))

    with (
        patch("openai.AsyncOpenAI", return_value=client),
        pytest.raises(RuntimeError, match="boom"),
    ):
        await _transcribe_with_whisper(audio, _TEST_SETTINGS)
    assert client.audio.transcriptions.create.await_count == 1


@pytest.mark.asyncio
async def test_stt_provider_is_built_from_settings(audio_file: Path, settings: Settings) -> None:
    """Every STT provider gets the run's Settings and its model id, nothing provider-specific."""
    seen: dict[str, Any] = {}

    class _Capture:
        def __init__(self, settings: Settings, model: str) -> None:
            seen["settings"] = settings
            seen["model"] = model
            raise RuntimeError("stop here")

    entry = RegisteredModel(
        benchmark=Benchmark.STT,
        provider="guava",
        model="daytona-stt",
        source=Source.OFFICIAL_API,
        collected=True,
        visibility="partner",
    )
    item = SimpleNamespace(
        path=audio_file,
        transcript="hello",
        duration_sec=0.032,
        speech_end_offset_ms=None,
        sample_id=None,
    )
    cfg = settings.model_copy(
        update={
            "guava_api_key": SecretStr("k"),
            "guava_base_url": "https://guava.test",
            "guava_stt_domain": "healthcare",
        }
    )

    with patch(
        "coval_bench.runner.orchestrator._get_stt_providers", return_value={"guava": _Capture}
    ):
        await _run_stt_item(
            entry=entry, item=item, run_id=0, gate=ModelGate(1), settings=cfg, writer=None
        )

    assert seen["settings"] is cfg
    assert seen["model"] == "daytona-stt"


def test_gate_key_follows_the_provider_class_single_connection_flag() -> None:
    """A provider class asking for one connection shares a lock across its
    models; everyone else, unknown providers included, locks per model."""
    from coval_bench.providers.stt.zoom import ZoomSTTProvider

    assert _gate_key(_stt_entry("zoom", "scribe"), ZoomSTTProvider) == _gate_key(
        _stt_entry("zoom", "scribe-pro"), ZoomSTTProvider
    )
    assert _gate_key(_stt_entry("acme", "stt-1"), None) != _gate_key(
        _stt_entry("acme", "stt-2"), None
    )
