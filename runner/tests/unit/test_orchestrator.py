# Copyright 2026 The Coval Benchmarks Authors
# SPDX-License-Identifier: Apache-2.0


from __future__ import annotations

import contextlib
import wave
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from itertools import count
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
from coval_bench.db.models import Benchmark, Result, ResultStatus, Run, RunStatus
from coval_bench.providers.base import TranscriptionResult, TTSResult
from coval_bench.registries import RegisteredModel, Source
from coval_bench.runner import persistence
from coval_bench.runner.gate import ModelGate
from coval_bench.runner.orchestrator import (
    ProviderReliability,
    _dead_providers,
    _gate_key,
    _provider_reliability,
    _run_stt_item,
    _run_tts_item,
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


def _tts_entry(provider: str, model: str, voice: str, *, active: bool = True) -> RegisteredModel:
    return RegisteredModel(
        benchmark=Benchmark.TTS,
        provider=provider,
        model=model,
        voice=voice,
        collected=active,
        visibility="public",
    )


def _make_run(run_id: int = 1) -> Run:
    return Run(
        id=run_id,
        started_at=datetime.now(tz=UTC),
        finished_at=None,
        dataset_id="stt-v1",
        dataset_sha256="abc123",
        status=RunStatus.RUNNING,
        error=None,
    )


_sample_ids = count()


def _make_dataset_item(path: Path, transcript: str = "hello world") -> Any:
    """Return a namespace acting as a DatasetItem."""
    item = MagicMock()
    item.path = path
    item.sample_id = f"sample-{next(_sample_ids)}"
    item.transcript = transcript
    item.duration_sec = 1.0
    item.sha256 = "abc"
    item.speech_end_offset_ms = 100.0
    item.metadata = {}
    return item


def _make_tts_item(transcript: str = "hello world") -> Any:
    item = MagicMock()
    item.testcase_id = f"tts-{next(_sample_ids)}"
    item.transcript = transcript
    item.spoken_reference = None
    return item


def _good_transcription() -> TranscriptionResult:
    return TranscriptionResult(
        provider="deepgram",
        ttft_seconds=0.25,
        total_time=0.9,
        audio_to_final_seconds=0.85,
        first_token_content="hello",  # noqa: S106 — not a password
        complete_transcript="hello world",
    )


def _make_stub_writer(run: Run) -> MagicMock:
    writer = MagicMock()
    writer.start_run = AsyncMock(return_value=run)
    writer._persisted_rows = []
    writer.capture_results = AsyncMock()
    writer.finish_run = AsyncMock()
    writer.finish_run_exact = writer.finish_run
    writer.mark_run_capture_pending = AsyncMock()
    writer.preflight_required_capture_schema = AsyncMock()
    writer.refresh_window_views = AsyncMock(return_value="published")
    writer.rebuild_run_rollup = AsyncMock()
    return writer


# ---------------------------------------------------------------------------
# Context manager that stubs all sibling modules via orchestrator's helpers
# ---------------------------------------------------------------------------


@contextlib.asynccontextmanager
async def _orchestrator_env(  # noqa: ANN202
    *,
    audio_path: Path,
    stt_items: list[Any] | None = None,
    tts_items: list[Any] | None = None,
    stt_providers: dict[str, Any] | None = None,
    tts_providers: dict[str, Any] | None = None,
    run: Run | None = None,
    writer: MagicMock | None = None,
) -> AsyncIterator[dict[str, Any]]:
    """Stub all sibling modules accessed through orchestrator's lazy-import helpers.

    The orchestrator uses ``_get_db_symbols()``, ``_get_stt_providers()``,
    ``_get_tts_providers()``, and ``_get_load_dataset()`` to resolve dependencies
    at call time.  We patch these helpers directly.
    """
    if run is None:
        run = _make_run()
    if writer is None:
        writer = _make_stub_writer(run)
    writer._persisted_rows = []
    if stt_items is None:
        stt_items = [_make_dataset_item(audio_path)]
    if tts_items is None:
        tts_items = [_make_tts_item()]
    if stt_providers is None:
        stt_providers = {}
    if tts_providers is None:
        tts_providers = {}

    for cls in (*stt_providers.values(), *tts_providers.values()):
        if not hasattr(cls, "warmup") or not isinstance(cls.warmup, AsyncMock):
            cls.warmup = AsyncMock(return_value=None)

    stt_dataset = MagicMock()
    stt_dataset.items = stt_items
    tts_dataset = MagicMock()
    tts_dataset.items = tts_items

    def _load_dataset(
        dataset_id: str, *, settings: Any, sample_size: int | None = None, rng: Any = None
    ) -> Any:
        return stt_dataset if dataset_id == "stt-v1" else tts_dataset

    fake_pool = MagicMock()

    @contextlib.asynccontextmanager
    async def _fake_lifespan_pool(s: Any) -> AsyncIterator[MagicMock]:
        yield fake_pool

    # models_mod stub
    models_mod = MagicMock()
    models_mod.Benchmark = Benchmark
    models_mod.Result = Result
    models_mod.ResultStatus = ResultStatus
    models_mod.RunStatus = RunStatus

    def _fake_get_db_symbols() -> tuple[Any, Any, Any, Any]:
        return _fake_lifespan_pool, MagicMock(return_value=writer), RunStatus, models_mod

    compute_wer_real = __import__("coval_bench.metrics", fromlist=["compute_wer"]).compute_wer
    compute_rtf_real = __import__("coval_bench.metrics", fromlist=["compute_rtf"]).compute_rtf

    with (
        patch(
            "coval_bench.runner.orchestrator._get_db_symbols",
            side_effect=_fake_get_db_symbols,
        ),
        patch(
            "coval_bench.runner.orchestrator._get_stt_providers",
            return_value=stt_providers,
        ),
        patch(
            "coval_bench.runner.orchestrator._get_tts_providers",
            return_value=tts_providers,
        ),
        patch(
            "coval_bench.runner.orchestrator._get_load_dataset",
            return_value=_load_dataset,
        ),
        patch(
            "coval_bench.runner.orchestrator._get_metrics",
            return_value=(compute_wer_real, compute_rtf_real),
        ),
        patch(
            "coval_bench.runner.orchestrator._get_manifest_sha256",
            return_value=lambda _dataset_id: "a" * 64,
        ),
        patch("google.cloud.storage.Client", return_value=object()),
        patch("coval_bench.runner.capture.preflight_capture_storage"),
        patch(
            "coval_bench.runner.capture.upload_run_state",
            return_value=(None, "a" * 64),
        ),
        patch(
            "coval_bench.runner.persistence.persist_capture", new_callable=AsyncMock
        ) as persist_capture,
    ):

        async def _persist_capture(**kwargs: Any) -> str:
            rows = _CAPTURED_RESULTS.pop(id(kwargs["envelope"]))
            writer._persisted_rows.extend(rows)
            await writer.capture_results(
                rows,
                created_at=kwargs["envelope"].payload["captured_at"],
                envelope=kwargs["envelope"],
            )
            return "completed"

        persist_capture.side_effect = _persist_capture
        yield {
            "writer": writer,
            "stt_dataset": stt_dataset,
            "tts_dataset": tts_dataset,
            "persist_capture": persist_capture,
        }


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


# Results handed to each envelope, keyed by envelope identity, so capture fakes
# can report what was captured without decoding the frozen payload.
_CAPTURED_RESULTS: dict[int, list[Any]] = {}
_prepare_capture_envelope = persistence.prepare_capture_envelope


def _prepare_and_keep_results(**kwargs: Any) -> Any:
    envelope = _prepare_capture_envelope(**kwargs)
    _CAPTURED_RESULTS[id(envelope)] = list(kwargs["results"])
    return envelope


async def _capture_rows(**kwargs: Any) -> str:
    writer = kwargs["writer"]
    rows = _CAPTURED_RESULTS.pop(id(kwargs["envelope"]))
    writer._persisted_rows.extend(rows)
    await writer.capture_results(
        rows,
        created_at=kwargs["envelope"].payload["captured_at"],
        envelope=kwargs["envelope"],
    )
    return "completed"


@pytest.fixture(autouse=True)
def _local_capture(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep orchestration tests local while exercising required capture routing."""
    monkeypatch.setattr(
        "coval_bench.runner.persistence.prepare_capture_envelope", _prepare_and_keep_results
    )
    monkeypatch.setattr("google.cloud.storage.Client", MagicMock(return_value=object()))
    monkeypatch.setattr("coval_bench.runner.capture.preflight_capture_storage", MagicMock())
    monkeypatch.setattr(
        "coval_bench.runner.capture.upload_run_state", MagicMock(return_value=(None, "a" * 64))
    )
    monkeypatch.setattr(
        "coval_bench.runner.persistence.persist_capture", AsyncMock(side_effect=_capture_rows)
    )
    monkeypatch.setattr(
        "coval_bench.runner.orchestrator._get_manifest_sha256", lambda: lambda _dataset_id: "a" * 64
    )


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
# 3. test_full_failure
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_refresh_series_bucket_retries_transient_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A transient refresh failure is retried independently."""
    from coval_bench.runner import orchestrator

    monkeypatch.setattr(orchestrator, "_BUCKET_REFRESH_RETRY_DELAY_S", 0.0)
    writer = MagicMock()
    writer.rebuild_run_rollup = AsyncMock(side_effect=[RuntimeError("blip"), None])

    await orchestrator._refresh_series_bucket(writer, 1)

    assert writer.rebuild_run_rollup.await_count == 2


@pytest.mark.asyncio
async def test_refresh_series_bucket_never_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    """Exhausting refresh attempts logs and returns instead of raising."""
    from coval_bench.runner import orchestrator

    monkeypatch.setattr(orchestrator, "_BUCKET_REFRESH_RETRY_DELAY_S", 0.0)
    writer = MagicMock()
    writer.rebuild_run_rollup = AsyncMock(side_effect=RuntimeError("db down"))

    await orchestrator._refresh_series_bucket(writer, 1)

    assert writer.rebuild_run_rollup.await_count == 3


# ---------------------------------------------------------------------------
# 4. test_retry_succeeds_on_third_attempt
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


# ---------------------------------------------------------------------------
# 5. test_retry_exhausted
# ---------------------------------------------------------------------------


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
# 14-17. degraded results that return (no raise) are marked FAILED
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_stt_timing_includes_finalization_diagnostics(
    audio_file: Path, settings: Settings
) -> None:
    configured = settings.model_copy(update={"benchmark_artifact_bucket": "private-artifacts"})
    transcription = _good_transcription()
    transcription.finalization_latency_seconds = 0.12
    transcription.finalization_trigger = "manual"
    transcription.final_audio_window_end_seconds = 1.8
    transcription.finalization_warning_code = None
    transcription.finalization_timed_out = False
    provider = MagicMock()
    provider.measure_ttft = AsyncMock(return_value=transcription)
    writer = _make_stub_writer(_make_run())

    async with _orchestrator_env(
        audio_path=audio_file,
        stt_providers={"deepgram": MagicMock(return_value=provider)},
        writer=writer,
    ):
        with patch(
            "coval_bench.runner.persistence.prepare_capture_envelope",
            side_effect=persistence.prepare_capture_envelope,
        ) as prepare:
            await _run_stt_item(
                entry=_stt_entry("deepgram", "flux-general-en"),
                item=_make_dataset_item(audio_file),
                run_id=1,
                gate=ModelGate(1),
                settings=configured,
                writer=writer,
                dataset_id="stt-v3",
                dataset_sha256="a" * 64,
                artifact_client=object(),
            )

    assert prepare.call_args is not None
    timing = prepare.call_args.kwargs["timing_events"]
    assert timing["finalization_latency_seconds"] == 0.12
    assert timing["finalization_trigger"] == "manual"
    assert timing["final_audio_window_end_seconds"] == 1.8
    assert timing["finalization_warning_code"] is None
    assert timing["finalization_timed_out"] is False


# ---------------------------------------------------------------------------
# Run-level alert events — RUN_FAILED / RUN_PARTIAL
#
# These literal event strings are what the Cloud Logging metrics in
# benchmark-infra filter on, so the assertions below are a contract with the
# alerting stack, not just internal logging detail.
# ---------------------------------------------------------------------------


def _result(
    provider: str,
    benchmark: Benchmark,
    status: ResultStatus,
    error: str | None,
    metric_type: str = "TTFT",
) -> Result:
    return Result(
        run_id=1,
        provider=provider,
        model="m1",
        benchmark=benchmark,
        metric_type=metric_type,
        metric_value=None if status is ResultStatus.FAILED else 1.0,
        metric_units="ms",
        status=status,
        error=error,
    )


def test_dead_providers_keyed_by_benchmark() -> None:
    """A dead TTS model is not masked by the same provider's healthy STT rows."""
    results = [
        _result("openai", Benchmark.TTS, ResultStatus.FAILED, "no audio"),
        _result("openai", Benchmark.TTS, ResultStatus.FAILED, "no audio"),
        _result("openai", Benchmark.TTS, ResultStatus.FAILED, "no audio"),
        _result("openai", Benchmark.STT, ResultStatus.SUCCESS, None),
    ]

    dead = _dead_providers(results, ResultStatus)

    assert dead == ["TTS:openai/m1 (no audio)"]


def test_dead_providers_reports_most_common_reason() -> None:
    """The reason carried is the dominant one, not whichever row came first."""
    results = [
        _result("hume", Benchmark.TTS, ResultStatus.FAILED, "one-off blip"),
        _result("hume", Benchmark.TTS, ResultStatus.FAILED, "stream closed"),
        _result("hume", Benchmark.TTS, ResultStatus.FAILED, "stream closed"),
    ]

    dead = _dead_providers(results, ResultStatus)

    assert dead == ["TTS:hume/m1 (stream closed)"]


def test_dead_providers_skips_partly_healthy_provider() -> None:
    """One flaky item is not a dead provider — that threshold is what avoids noise."""
    results = [
        _result("deepgram", Benchmark.STT, ResultStatus.FAILED, "timeout"),
        _result("deepgram", Benchmark.STT, ResultStatus.SUCCESS, None),
    ]

    assert _dead_providers(results, ResultStatus) == []


def test_dead_providers_handles_missing_reason() -> None:
    """A failed row with no error still names the provider rather than crashing."""
    results = [_result("rime", Benchmark.TTS, ResultStatus.FAILED, None) for _ in range(3)]

    assert _dead_providers(results, ResultStatus) == ["TTS:rime/m1 (no reason reported)"]


def test_provider_reliability_counts_items_not_rows() -> None:
    """Only the verdict metric is counted, so the WER and component rows of a
    successful item do not inflate the tally."""
    results = [
        _result("cartesia", Benchmark.TTS, ResultStatus.SUCCESS, None, metric_type="TTFA"),
        _result("cartesia", Benchmark.TTS, ResultStatus.SUCCESS, None, metric_type="TTFARoundtrip"),
        _result("cartesia", Benchmark.TTS, ResultStatus.SUCCESS, None, metric_type="WER"),
        _result(
            "cartesia", Benchmark.TTS, ResultStatus.FAILED, "stream closed", metric_type="TTFA"
        ),
    ]

    assert _provider_reliability(results, ResultStatus) == [
        ProviderReliability(
            benchmark="TTS",
            provider="cartesia",
            model="m1",
            succeeded=1,
            provider_failures=1,
            key_failures=0,
        )
    ]


def test_provider_reliability_separates_key_failures() -> None:
    """An exhausted or rejected key is our problem, not the provider's."""
    results = [
        _result("hume", Benchmark.TTS, ResultStatus.FAILED, "HTTP 401 Unauthorized", "TTFA"),
        _result("hume", Benchmark.TTS, ResultStatus.FAILED, "insufficient credits", "TTFA"),
        _result("hume", Benchmark.TTS, ResultStatus.FAILED, "HTTP 500 upstream error", "TTFA"),
        _result("hume", Benchmark.TTS, ResultStatus.FAILED, None, "TTFA"),
    ]

    assert _provider_reliability(results, ResultStatus) == [
        ProviderReliability(
            benchmark="TTS",
            provider="hume",
            model="m1",
            succeeded=0,
            provider_failures=2,
            key_failures=2,
        )
    ]


def test_provider_reliability_uses_audio_to_final_for_stt() -> None:
    """STT is judged on AudioToFinal, which no model is excluded from; a TTFT
    row that is missing because of METRIC_EXCLUSIONS must not hide the item."""
    results = [
        _result("zoom", Benchmark.STT, ResultStatus.SUCCESS, None, "AudioToFinal"),
        _result("zoom", Benchmark.STT, ResultStatus.FAILED, "timeout", "AudioToFinal"),
        _result("zoom", Benchmark.STT, ResultStatus.FAILED, "timeout", "RTF"),
    ]

    assert _provider_reliability(results, ResultStatus) == [
        ProviderReliability(
            benchmark="STT",
            provider="zoom",
            model="m1",
            succeeded=1,
            provider_failures=1,
            key_failures=0,
        )
    ]


def test_provider_reliability_keyed_by_benchmark() -> None:
    """A provider registered for both modalities gets one entry per benchmark."""
    results = [
        _result("openai", Benchmark.TTS, ResultStatus.FAILED, "no audio", "TTFA"),
        _result("openai", Benchmark.STT, ResultStatus.SUCCESS, None, "AudioToFinal"),
    ]

    entries = _provider_reliability(results, ResultStatus)

    assert [(e.benchmark, e.succeeded, e.provider_failures) for e in entries] == [
        ("STT", 1, 0),
        ("TTS", 0, 1),
    ]


@pytest.mark.asyncio
async def test_missing_local_key_is_not_a_provider_failure(settings: Settings) -> None:
    from coval_bench.providers.tts.cartesia import CartesiaTTSProvider

    with patch(
        "coval_bench.runner.orchestrator._get_tts_providers",
        return_value={"cartesia": CartesiaTTSProvider},
    ):
        rows = await _run_tts_item(
            entry=_tts_entry("cartesia", "sonic-3", "luna"),
            item=_make_tts_item("hello world"),
            run_id=1,
            gate=ModelGate(1),
            settings=settings.model_copy(update={"cartesia_api_key": None}),
        )

    assert _provider_reliability(rows, ResultStatus) == [
        ProviderReliability(
            benchmark="TTS",
            provider="cartesia",
            model="sonic-3",
            succeeded=0,
            provider_failures=0,
            key_failures=1,
        )
    ]


def test_dead_providers_ignores_small_shards() -> None:
    """Failing every item of a sub-threshold shard is a blip, not a dead provider.

    Most scheduled runs give each model a single item; one transient failure
    there must not page. The metric fan-out is the trap: one failed item
    produces several FAILED rows, which must count as one item, not many.
    """
    one_item_fanned_out = [
        _result("together", Benchmark.STT, ResultStatus.FAILED, "503", metric_type=m)
        for m in ("TTFT", "AudioToFinal", "RTF")
    ]

    assert _dead_providers(one_item_fanned_out, ResultStatus) == []


def test_dead_providers_counts_items_by_busiest_metric() -> None:
    """Threshold items are counted per metric, so fan-out doesn't inflate them.

    Three items × two metrics is six FAILED rows but only three items — exactly
    at the floor, so the provider is reported.
    """
    results = [
        _result("together", Benchmark.STT, ResultStatus.FAILED, "503", metric_type=m)
        for m in ("TTFT", "AudioToFinal")
        for _ in range(3)
    ]

    assert _dead_providers(results, ResultStatus) == ["STT:together/m1 (503)"]


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("ttft_seconds", 0.4),
        ("audio_to_final_seconds", 1.2),
        ("complete_transcript", "hello"),
    ],
)
def test_stt_silent_failure_ignores_a_result_that_produced_something(
    field: str, value: object
) -> None:
    """Any real measurement means the item is not a silent failure.

    Deliberately narrow: a provider can send a final segment with empty text, which
    still yields a valid TTFT/AudioToFinal. Failing the item on an empty transcript
    alone would discard real latency data and shrink sample counts.
    """
    result = TranscriptionResult(provider="deepgram", **{field: value})  # type: ignore[arg-type]

    assert _stt_silent_failure(result) is None


def test_stt_silent_failure_ignores_partials_only() -> None:
    """Partial transcripts arrived, so the stream was not silent."""
    result = TranscriptionResult(provider="together", partial_transcripts=["par"])

    assert _stt_silent_failure(result) is None


# ---------------------------------------------------------------------------
# Capture lifecycle
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("outcome", "audio_removed"),
    [("pending", True), ("unacknowledged", False), ("conflict", False)],
)
async def test_required_tts_cleanup_waits_for_durable_capture_ack(
    outcome: str, audio_removed: bool, audio_file: Path, settings: Settings
) -> None:
    configured = settings.model_copy(
        update={
            "benchmark_artifact_bucket": "private-artifacts",
        }
    )
    provider = MagicMock()
    provider.synthesize = AsyncMock(
        return_value=TTSResult(
            provider="elevenlabs",
            model="eleven_flash_v2_5",
            voice="voice",
            ttfa_ms=120.0,
            audio_path=audio_file,
            error=None,
        )
    )
    writer = _make_stub_writer(_make_run())

    async with _orchestrator_env(
        audio_path=audio_file,
        tts_providers={"elevenlabs": MagicMock(return_value=provider)},
        writer=writer,
    ):
        with (
            patch(
                "coval_bench.runner.orchestrator._transcribe_with_whisper",
                side_effect=RuntimeError("whisper unavailable"),
            ),
            patch(
                "coval_bench.runner.persistence.persist_capture",
                new_callable=AsyncMock,
                return_value=outcome,
            ) as persist,
        ):
            await _run_tts_item(
                entry=_tts_entry("elevenlabs", "eleven_flash_v2_5", "voice"),
                item=_make_tts_item(),
                run_id=1,
                gate=ModelGate(1),
                settings=configured,
                writer=writer,
                dataset_sha256="a" * 64,
                artifact_client=object(),
                capture_outcomes=[],
            )

    persist.assert_awaited_once()
    assert (not audio_file.exists()) is audio_removed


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
async def test_tts_wer_scores_against_spoken_reference(
    audio_file: Path, settings: Settings
) -> None:
    """When an item carries a spoken reference, WER is measured against it, not the prompt."""
    provider = MagicMock()
    provider.synthesize = AsyncMock(
        return_value=TTSResult(
            provider="elevenlabs",
            model="eleven_flash_v2_5",
            voice="voice",
            ttfa_ms=120.0,
            audio_path=audio_file,
            error=None,
        )
    )
    item = _make_tts_item("Your reference is LT-507.")
    item.spoken_reference = "your reference is l t five oh seven"

    async with _orchestrator_env(
        audio_path=audio_file, tts_providers={"elevenlabs": MagicMock(return_value=provider)}
    ):
        with patch(
            "coval_bench.runner.orchestrator._transcribe_with_whisper",
            new_callable=AsyncMock,
            return_value="your reference is l t five oh seven",
        ):
            results = await _run_tts_item(
                entry=_tts_entry("elevenlabs", "eleven_flash_v2_5", "voice"),
                item=item,
                run_id=1,
                gate=ModelGate(1),
                settings=settings,
            )

    wer_rows = [r for r in results if r.metric_type == "WER"]
    assert len(wer_rows) == 1
    assert wer_rows[0].metric_value == 0.0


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
