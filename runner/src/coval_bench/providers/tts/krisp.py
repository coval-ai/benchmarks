# Copyright 2026 The Coval Benchmarks Authors
# SPDX-License-Identifier: Apache-2.0

"""Krisp real-time TTS provider (WebSocket, beta).

A session token minted from the API key goes on the socket. The client sends a
JSON hello and waits for ``ready``, then sends text; audio comes back as binary
frames of 16-bit mono PCM at 24 kHz until a ``Done`` message.
Protocol: https://sdk-docs.krisp.ai/docs/realtime-tts
"""

from __future__ import annotations

import asyncio
import json
import time
from typing import Any

import websockets.asyncio.client as ws_client

from coval_bench.config import Settings
from coval_bench.providers._krisp import error_message, session_token
from coval_bench.providers.base import TTSProvider, TTSResult
from coval_bench.providers.tts._common import Synthesis

_WS_URL = "wss://streaming.krisp.ai/tts"
_SAMPLE_RATE = 24000
_READY_TIMEOUT_S = 15.0


class KrispTTSProvider(TTSProvider):
    """Krisp streaming TTS provider; the voice is a name from Krisp's voice registry."""

    def __init__(self, settings: Settings, model: str, voice: str) -> None:
        if not voice:
            raise ValueError("Krisp TTS requires a voice (a name from the Krisp voice registry)")
        self._model = model
        self._voice = voice

        api_key = settings.krisp_api_key
        if api_key is None or not api_key.get_secret_value().strip():
            raise ValueError("krisp_api_key is required in Settings")
        self._api_key = api_key

    @property
    def name(self) -> str:
        return f"krisp-{self._model}"

    @property
    def model(self) -> str:
        return self._model

    async def _wait_ready(self, ws: ws_client.ClientConnection, synthesis: Synthesis) -> None:
        try:
            async with asyncio.timeout(_READY_TIMEOUT_S):
                async for raw in ws:
                    if isinstance(raw, bytes):
                        continue
                    msg: dict[str, Any] = json.loads(raw)
                    if msg.get("type") == "ready":
                        return
                    if msg.get("type") == "error":
                        synthesis.status_code = (msg.get("error") or {}).get("status_code")
                        raise RuntimeError(f"Krisp session setup failed: {error_message(msg)}")
        except TimeoutError as exc:
            raise RuntimeError(
                f"Krisp did not signal ready within {_READY_TIMEOUT_S:.0f}s"
            ) from exc
        raise RuntimeError("Krisp stream closed before ready")

    async def synthesize(self, text: str) -> TTSResult:
        synthesis = Synthesis("krisp", self._model, self._voice, _SAMPLE_RATE)

        try:
            token = await session_token(self._api_key, "tts")
            headers = {"Authorization": f"api-key {token}"}
            async with ws_client.connect(_WS_URL, additional_headers=headers) as ws:
                await ws.send(
                    json.dumps({"model": self._model, "voice": self._voice, "language": "en-US"})
                )
                await self._wait_ready(ws, synthesis)

                synthesis.start = time.monotonic()
                await ws.send(json.dumps({"type": "text", "text": text}))
                await ws.send(json.dumps({"type": "end"}))

                async for raw in ws:
                    if isinstance(raw, bytes):
                        synthesis.add_chunk(raw)
                        continue
                    msg = json.loads(raw)
                    if msg.get("type") == "error":
                        synthesis.status_code = (msg.get("error") or {}).get("status_code")
                        raise RuntimeError(error_message(msg))
                    if msg.get("type") == "Done":
                        break
                    synthesis.keep_frame(raw)

        except Exception as exc:
            synthesis.fail(exc)

        return synthesis.result()
