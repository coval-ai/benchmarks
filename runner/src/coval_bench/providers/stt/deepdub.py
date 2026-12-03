# Copyright 2026 The Coval Benchmarks Authors
# SPDX-License-Identifier: Apache-2.0

"""Deepdub real-time STT provider.

Speaks the Soniox real-time WebSocket protocol (JSON start frame, binary audio,
token messages with ``is_final``) on Deepdub's own host:
  wss://wsgw.deepdub.ai/transcribe-websocket
Auth: Authorization: Bearer <key>
"""

from __future__ import annotations

import json
from typing import Any

from coval_bench.config import Settings
from coval_bench.providers.stt._streaming import Transcription, WebSocketSTTProvider

_WS_URL = "wss://wsgw.deepdub.ai/transcribe-websocket"


class DeepdubSTTProvider(WebSocketSTTProvider):
    """Deepdub streaming STT provider."""

    # Tokens carry their own leading spaces.
    _FINAL_JOIN = ""
    _SAMPLE_RATE = 16000

    def __init__(self, settings: Settings, model: str) -> None:
        super().__init__(settings, model)
        self._api_key = self._require_secret("deepdub_api_key")

    @property
    def name(self) -> str:
        return "deepdub"

    def _ws_url(self, sample_rate: int) -> str:
        return _WS_URL

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self._api_key.get_secret_value()}"}

    async def _open(self, ws: Any, tx: Transcription, sample_rate: int) -> None:
        await ws.send(
            json.dumps(
                {
                    "model": self._model,
                    "audio_format": "pcm_s16le",
                    "sample_rate": sample_rate,
                    "num_channels": 1,
                    "language_hints": ["en"],
                }
            )
        )

    async def _end_audio(self, ws: Any, tx: Transcription) -> None:
        # End-of-audio is an empty text frame; an empty binary frame is just an empty chunk.
        await ws.send("")

    def _on_message(self, msg: Any, now: float, tx: Transcription) -> bool:
        if msg.get("error_code") or msg.get("error_message"):
            code = msg.get("error_code")
            tx.fail(str(msg.get("error_message") or f"Deepdub STT error (code {code})"))
            self._log.warning("deepdub_stt_error", msg=msg)
            return True

        for token in msg.get("tokens") or []:
            text = str(token.get("text", ""))
            if not text:
                continue
            if token.get("is_final"):
                tx.final(text, now)
            else:
                tx.partial(text, now)

        return bool(msg.get("finished"))
