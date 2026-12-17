# Copyright 2026 The Coval Benchmarks Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for coval_bench.providers.stt.gladia (GladiaSTTProvider).

The session-init POST is mocked with a fake httpx client; the WebSocket is
replayed with FakeWebSocket — no live network calls are made. Each final
``transcript`` message is a complete utterance, so the transcript is the
in-order join of every final.
"""

from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from coval_bench.config import Settings
from coval_bench.metrics.wer import compute_wer
from coval_bench.providers.stt.gladia import GladiaSTTProvider
from tests.providers.fakes import FakeWebSocket, fake_connect
from tests.providers.stt.conftest import load_fixture_events, make_settings

_WS_URL = "wss://us.api.gladia.io/v2/live/test-session"


def make_provider() -> GladiaSTTProvider:
    return GladiaSTTProvider(make_settings())


def _fake_http_client(response: httpx.Response) -> Any:
    client = MagicMock()
    client.__aenter__ = AsyncMock(return_value=client)
    client.__aexit__ = AsyncMock(return_value=False)
    client.post = AsyncMock(return_value=response)
    return client


def _init_ok() -> httpx.Response:
    return httpx.Response(200, json={"id": "test-session", "url": _WS_URL})


# ---------------------------------------------------------------------------
# Happy path — finals joined in order
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_gladia_success(stt_settings: Settings, audio_pcm_bytes: bytes) -> None:
    events = load_fixture_events("gladia", "events-success")
    provider = GladiaSTTProvider(stt_settings)

    with (
        patch(
            "coval_bench.providers.stt.gladia.httpx.AsyncClient",
            return_value=_fake_http_client(_init_ok()),
        ),
        patch(
            "coval_bench.providers.stt._streaming.ws_client.connect",
            return_value=fake_connect(events),
        ),
    ):
        result = await provider.measure_ttft(
            audio_data=audio_pcm_bytes,
            channels=1,
            sample_width=2,
            sample_rate=16000,
        )

    assert result.error is None
    assert result.ttft_seconds is not None
    assert result.ttft_seconds >= 0
    assert result.first_token_content == "hello"  # noqa: S105
    assert result.complete_transcript == "hello world how are you"
    assert result.word_count == 5
    assert result.audio_to_final_seconds is not None
    wer = compute_wer("hello world how are you", result.complete_transcript)
    assert wer.wer_percentage == pytest.approx(0.0)


@pytest.mark.asyncio
async def test_gladia_partials_only_falls_back_to_longest(
    stt_settings: Settings, audio_pcm_bytes: bytes
) -> None:
    """With no final, the longest partial is salvaged as the transcript."""
    events: list[Any] = [
        {"type": "transcript", "data": {"is_final": False, "utterance": {"text": "hello"}}},
        {"type": "transcript", "data": {"is_final": False, "utterance": {"text": "hello world"}}},
    ]
    provider = GladiaSTTProvider(stt_settings)

    with (
        patch(
            "coval_bench.providers.stt.gladia.httpx.AsyncClient",
            return_value=_fake_http_client(_init_ok()),
        ),
        patch(
            "coval_bench.providers.stt._streaming.ws_client.connect",
            return_value=fake_connect(events),
        ),
    ):
        result = await provider.measure_ttft(
            audio_data=audio_pcm_bytes,
            channels=1,
            sample_width=2,
            sample_rate=16000,
        )

    assert result.error is None
    assert result.ttft_seconds is not None  # first partial still marks first token
    assert result.complete_transcript == "hello world"
    assert result.audio_to_final_seconds is None


# ---------------------------------------------------------------------------
# Provider name and model
# ---------------------------------------------------------------------------


def test_provider_name() -> None:
    assert make_provider().name == "gladia-solaria-1"


def test_provider_model() -> None:
    assert make_provider().model == "solaria-1"


# ---------------------------------------------------------------------------
# Construction errors
# ---------------------------------------------------------------------------


def test_missing_api_key_raises() -> None:
    with pytest.raises(ValueError, match="gladia_api_key is required"):
        GladiaSTTProvider(make_settings(gladia_api_key=None))


# ---------------------------------------------------------------------------
# Failure path — session init rejected
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_gladia_init_failure(stt_settings: Settings, audio_pcm_bytes: bytes) -> None:
    provider = GladiaSTTProvider(stt_settings)
    response = httpx.Response(401, json={"message": "Invalid API key"})

    with patch(
        "coval_bench.providers.stt.gladia.httpx.AsyncClient",
        return_value=_fake_http_client(response),
    ):
        result = await provider.measure_ttft(
            audio_data=audio_pcm_bytes,
            channels=1,
            sample_width=2,
            sample_rate=16000,
        )

    assert result.error is not None
    assert "session init failed" in result.error
    assert "401" in result.error
    assert result.complete_transcript is None
    assert result.ttft_seconds is None


# ---------------------------------------------------------------------------
# Failure path — error event over the socket
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_gladia_error_event(stt_settings: Settings, audio_pcm_bytes: bytes) -> None:
    events = load_fixture_events("gladia", "events-error")
    provider = GladiaSTTProvider(stt_settings)

    with (
        patch(
            "coval_bench.providers.stt.gladia.httpx.AsyncClient",
            return_value=_fake_http_client(_init_ok()),
        ),
        patch(
            "coval_bench.providers.stt._streaming.ws_client.connect",
            return_value=fake_connect(events),
        ),
    ):
        result = await provider.measure_ttft(
            audio_data=audio_pcm_bytes,
            channels=1,
            sample_width=2,
            sample_rate=16000,
        )

    assert result.error is not None
    assert "Invalid or expired API key" in result.error
    assert result.complete_transcript is None


@pytest.mark.asyncio
async def test_gladia_cancels_sender_when_receiver_errors(
    stt_settings: Settings, audio_pcm_bytes: bytes
) -> None:
    """A receiver error cancels the still-streaming sender instead of draining it."""
    sent: list[Any] = []
    ws = FakeWebSocket(load_fixture_events("gladia", "events-error"), on_send=sent.append)
    cm = fake_connect(ws)
    provider = GladiaSTTProvider(stt_settings)

    with (
        patch(
            "coval_bench.providers.stt.gladia.httpx.AsyncClient",
            return_value=_fake_http_client(_init_ok()),
        ),
        patch("coval_bench.providers.stt._streaming.ws_client.connect", return_value=cm),
    ):
        result = await provider.measure_ttft(
            audio_data=audio_pcm_bytes, channels=1, sample_width=2, sample_rate=16000
        )

    assert result.error is not None
    assert "Invalid or expired API key" in result.error
    assert sent
    # stop_recording is the sender's only text frame; its absence == cancelled mid-stream.
    assert not any(isinstance(frame, str) for frame in sent)


# ---------------------------------------------------------------------------
# Failure path — empty stream
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_gladia_empty_stream(stt_settings: Settings, audio_pcm_bytes: bytes) -> None:
    provider = GladiaSTTProvider(stt_settings)

    with (
        patch(
            "coval_bench.providers.stt.gladia.httpx.AsyncClient",
            return_value=_fake_http_client(_init_ok()),
        ),
        patch(
            "coval_bench.providers.stt._streaming.ws_client.connect",
            return_value=fake_connect([]),
        ),
    ):
        result = await provider.measure_ttft(
            audio_data=audio_pcm_bytes,
            channels=1,
            sample_width=2,
            sample_rate=16000,
        )

    assert result.complete_transcript is None
    assert result.ttft_seconds is None


# ---------------------------------------------------------------------------
# Solaria-3 — Gladia Connect host, key and served-model check
# ---------------------------------------------------------------------------


def _session(served: Any) -> httpx.Response:
    return httpx.Response(200, json={"id": "test-session", "models": {"served": served}})


async def _run_solaria_3(
    audio_pcm_bytes: bytes,
    lookup: httpx.Response | Exception | list[httpx.Response],
    model: str = "solaria-3-fast",
    init: httpx.Response | None = None,
) -> tuple[Any, Any]:
    provider = GladiaSTTProvider(make_settings(gladia_connect_api_key="connect-key"), model)
    client = _fake_http_client(init or _init_ok())
    if isinstance(lookup, httpx.Response):
        client.get = AsyncMock(return_value=lookup)
    else:
        client.get = AsyncMock(side_effect=lookup)
    with (
        patch("coval_bench.providers.stt.gladia._LOOKUP_RETRY_S", 0),
        patch("coval_bench.providers.stt.gladia.httpx.AsyncClient", return_value=client),
        patch(
            "coval_bench.providers.stt._streaming.ws_client.connect",
            return_value=fake_connect(load_fixture_events("gladia", "events-success")),
        ),
    ):
        result = await provider.measure_ttft(
            audio_data=audio_pcm_bytes, channels=1, sample_width=2, sample_rate=16000
        )
    return result, client


@pytest.mark.asyncio
async def test_solaria_3_uses_connect_key_and_checks_served_model(audio_pcm_bytes: bytes) -> None:
    result, client = await _run_solaria_3(
        audio_pcm_bytes, _session([{"model": "solaria-3", "reason": "requested"}])
    )

    assert result.error is None
    assert result.complete_transcript == "hello world how are you"
    post = client.post.await_args
    assert post.args[0] == "https://us.api.gladia.io/v2/live"
    assert post.kwargs["headers"] == {"x-gladia-key": "connect-key"}
    assert post.kwargs["json"]["model"] == "solaria-3-fast"
    assert client.get.await_args.args[0] == "https://us.api.gladia.io/v2/live/test-session"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "served",
    [
        [{"model": "solaria-3", "reason": "fallback"}],
        [{"model": "solaria-3", "reason": "requested", "profile": "medium"}],
        [
            {"model": "solaria-3", "reason": "requested"},
            {"model": "solaria-1", "reason": "fallback"},
        ],
        ["solaria-3"],
        None,
    ],
)
async def test_solaria_3_fails_when_another_model_served(
    audio_pcm_bytes: bytes, served: Any
) -> None:
    result, _ = await _run_solaria_3(audio_pcm_bytes, _session(served))

    assert result.error is not None
    assert "served a different model than solaria-3-fast" in result.error


@pytest.mark.asyncio
async def test_solaria_3_fails_when_session_lookup_fails(audio_pcm_bytes: bytes) -> None:
    result, _ = await _run_solaria_3(audio_pcm_bytes, httpx.Response(500, text="boom"))

    assert result.error is not None
    assert "session lookup failed (HTTP 500)" in result.error


@pytest.mark.asyncio
async def test_solaria_3_retries_while_served_is_empty(audio_pcm_bytes: bytes) -> None:
    lookups = [_session([]), _session([{"model": "solaria-3", "reason": "requested"}])]
    result, client = await _run_solaria_3(audio_pcm_bytes, lookups)

    assert result.error is None
    assert client.get.await_count == 2


@pytest.mark.asyncio
async def test_solaria_3_accepts_a_null_profile(audio_pcm_bytes: bytes) -> None:
    served = [{"model": "solaria-3", "reason": "requested", "profile": None}]
    result, _ = await _run_solaria_3(audio_pcm_bytes, _session(served))

    assert result.error is None


@pytest.mark.asyncio
async def test_solaria_3_fails_when_session_lookup_times_out(audio_pcm_bytes: bytes) -> None:
    result, _ = await _run_solaria_3(audio_pcm_bytes, httpx.ReadTimeout(""))

    assert result.error == "Gladia session lookup failed: ReadTimeout"


@pytest.mark.asyncio
async def test_solaria_3_fails_when_init_returns_no_id(audio_pcm_bytes: bytes) -> None:
    init = httpx.Response(201, json={"url": _WS_URL})
    result, client = await _run_solaria_3(audio_pcm_bytes, _session([]), init=init)

    assert result.error == "Gladia session init returned no id"
    client.get.assert_not_awaited()


@pytest.mark.asyncio
async def test_solaria_1_uses_us_host_and_cloud_key(audio_pcm_bytes: bytes) -> None:
    settings = make_settings(gladia_api_key="cloud-key", gladia_connect_api_key="connect-key")
    client = _fake_http_client(_init_ok())
    client.get = AsyncMock()
    with (
        patch("coval_bench.providers.stt.gladia.httpx.AsyncClient", return_value=client),
        patch(
            "coval_bench.providers.stt._streaming.ws_client.connect",
            return_value=fake_connect(load_fixture_events("gladia", "events-success")),
        ),
    ):
        result = await GladiaSTTProvider(settings).measure_ttft(
            audio_data=audio_pcm_bytes, channels=1, sample_width=2, sample_rate=16000
        )

    assert result.error is None
    post = client.post.await_args
    assert post.args[0] == "https://us.api.gladia.io/v2/live"
    assert post.kwargs["headers"] == {"x-gladia-key": "cloud-key"}
    client.get.assert_not_awaited()


def test_solaria_3_requires_connect_key() -> None:
    with pytest.raises(ValueError, match="gladia_connect_api_key is required"):
        GladiaSTTProvider(make_settings(gladia_connect_api_key=None), "solaria-3")
