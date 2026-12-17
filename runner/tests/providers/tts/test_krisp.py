# Copyright 2026 The Coval Benchmarks Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for the Krisp WebSocket TTS provider.

The session-token POST is mocked with a fake httpx client and the WebSocket is
replayed with FakeWebSocket — no live network calls are made.
"""

from __future__ import annotations

import json
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from coval_bench.config import Settings
from coval_bench.providers.base import TTSResult
from coval_bench.providers.tts.krisp import KrispTTSProvider
from tests.providers.fakes import FakeWebSocket

from .conftest import make_pcm_bytes

_TOKEN = "session_key_test"  # noqa: S105


def _http_client(response: httpx.Response) -> Any:
    client = MagicMock()
    client.__aenter__ = AsyncMock(return_value=client)
    client.__aexit__ = AsyncMock(return_value=False)
    client.post = AsyncMock(return_value=response)
    return client


async def _run(
    settings: Settings,
    events: list[Any],
    token_response: httpx.Response | None = None,
) -> tuple[TTSResult, FakeWebSocket, MagicMock, Any]:
    ws = FakeWebSocket(events)
    connect = MagicMock(return_value=ws)
    client = _http_client(
        token_response or httpx.Response(200, json={"data": {"session_key": _TOKEN}})
    )
    with (
        patch("coval_bench.providers._krisp.httpx.AsyncClient", return_value=client),
        patch("coval_bench.providers.tts.krisp.ws_client.connect", connect),
    ):
        result = await KrispTTSProvider(settings, model="krisp-tts-v1", voice="Clara").synthesize(
            "Hello from Krisp"
        )
    return result, ws, connect, client


@pytest.mark.asyncio
async def test_krisp_tts_success(fake_settings: Settings) -> None:
    events: list[Any] = [
        {"type": "ready", "request_id": "r1", "voice": "Clara"},
        make_pcm_bytes(240),
        {"type": "end_of_sentence"},
        make_pcm_bytes(240),
        {"type": "Done"},
    ]
    result, ws, connect, client = await _run(fake_settings, events)

    assert result.error is None
    assert result.ttfa_ms is not None
    assert (result.provider, result.model, result.voice) == ("krisp", "krisp-tts-v1", "Clara")
    assert result.audio_path is not None
    assert result.audio_path.stat().st_size == 44 + 2 * len(make_pcm_bytes(240))
    result.audio_path.unlink()

    assert client.post.call_args.kwargs["headers"] == {"Authorization": "api-key test-krisp-key"}
    assert client.post.call_args.kwargs["json"] == {"usage_type": "tts", "expiration_ttl": 5}
    assert connect.call_args.kwargs["additional_headers"] == {"Authorization": f"api-key {_TOKEN}"}
    assert [json.loads(m) for m in ws.sent] == [
        {"model": "krisp-tts-v1", "voice": "Clara", "language": "en-US"},
        {"type": "text", "text": "Hello from Krisp"},
        {"type": "end"},
    ]


@pytest.mark.asyncio
async def test_krisp_tts_hello_rejected(fake_settings: Settings) -> None:
    events: list[Any] = [
        {
            "type": "error",
            "request_id": "r2",
            "error": {"code": "invalid_voice", "status_code": 400, "message": "Unknown voice"},
        },
    ]
    result, ws, _, _ = await _run(fake_settings, events)

    assert result.error == "Krisp session setup failed: Unknown voice (request_id=r2)"
    assert result.status_code == 400
    assert result.audio_path is None
    assert len(ws.sent) == 1


@pytest.mark.asyncio
async def test_krisp_tts_mid_stream_error_drops_audio(fake_settings: Settings) -> None:
    events: list[Any] = [
        {"type": "ready"},
        make_pcm_bytes(240),
        {
            "type": "error",
            "error": {"code": "balance_exhausted", "status_code": 403, "message": "No credit"},
        },
    ]
    result, _, _, _ = await _run(fake_settings, events)

    assert result.error == "No credit"
    assert result.status_code == 403
    assert result.audio_path is None


@pytest.mark.asyncio
async def test_krisp_tts_token_failure(fake_settings: Settings) -> None:
    result, _, connect, _ = await _run(
        fake_settings, [], token_response=httpx.Response(401, text="bad key")
    )

    assert result.error == "Krisp session token failed (HTTP 401): bad key"
    connect.assert_not_called()


def test_krisp_tts_missing_api_key_raises() -> None:
    with pytest.raises(ValueError, match="krisp_api_key is required"):
        KrispTTSProvider(Settings(krisp_api_key=None), model="krisp-tts-v1", voice="Clara")
