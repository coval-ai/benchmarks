# Copyright 2026 The Coval Benchmarks Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for coval_bench.providers.stt.deepdub (DeepdubSTTProvider).

Deepdub speaks the Soniox wire protocol, so the Soniox event fixtures are reused.
"""

from __future__ import annotations

import json
from typing import Any
from unittest.mock import patch

import pytest

from coval_bench.config import Settings
from coval_bench.providers.stt.deepdub import DeepdubSTTProvider
from tests.providers.fakes import fake_connect
from tests.providers.stt.conftest import load_fixture_events, make_settings

_CONNECT = "coval_bench.providers.stt._streaming.ws_client.connect"


@pytest.mark.asyncio
async def test_deepdub_success_and_wire_shape(
    stt_settings: Settings, audio_pcm_bytes: bytes
) -> None:
    provider = DeepdubSTTProvider(stt_settings, model="chorus")
    sent: list[Any] = []

    with patch(
        _CONNECT, return_value=fake_connect(load_fixture_events("soniox", "events-success"), sent)
    ) as connect:
        result = await provider.measure_ttft(audio_pcm_bytes, 1, 2, 16000, 0.5)

    assert result.error is None
    assert result.provider == "deepdub"
    assert result.ttft_seconds is not None
    assert result.audio_to_final_seconds is not None
    assert result.complete_transcript == "hello world how are you"

    assert connect.call_args.args[0] == "wss://wsgw.deepdub.ai/transcribe-websocket"
    assert connect.call_args.kwargs["additional_headers"] == {
        "Authorization": "Bearer test-api-key-00000000000000000000"
    }
    text_frames = [m for m in sent if isinstance(m, str)]
    assert json.loads(text_frames[0]) == {
        "model": "chorus",
        "audio_format": "pcm_s16le",
        "sample_rate": 16000,
        "num_channels": 1,
        "language_hints": ["en"],
    }
    assert text_frames[1:] == [""]
    assert b"".join(m for m in sent if isinstance(m, bytes)) == audio_pcm_bytes


@pytest.mark.asyncio
async def test_deepdub_error_message(stt_settings: Settings, audio_pcm_bytes: bytes) -> None:
    provider = DeepdubSTTProvider(stt_settings, model="chorus")

    with patch(_CONNECT, return_value=fake_connect(load_fixture_events("soniox", "events-error"))):
        result = await provider.measure_ttft(audio_pcm_bytes, 1, 2, 16000, 0.5)

    assert result.error == "Invalid or expired API key"


def test_missing_api_key_raises() -> None:
    with pytest.raises(ValueError, match="deepdub_api_key is required"):
        DeepdubSTTProvider(make_settings(deepdub_api_key=None), model="chorus")
