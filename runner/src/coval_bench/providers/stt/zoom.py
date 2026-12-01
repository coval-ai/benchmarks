# Copyright 2026 The Coval Benchmarks Authors
# SPDX-License-Identifier: Apache-2.0

"""Zoom Scribe live STT provider (WebSocket)."""

from __future__ import annotations

import json
from contextlib import AbstractAsyncContextManager
from typing import Any

import websockets.asyncio.client as ws_client
from websockets.typing import Subprotocol

from coval_bench.config import Settings
from coval_bench.providers.stt._streaming import Transcription, WebSocketSTTProvider

_WS_URL = "wss://api.zoom.us/v2/aiservices/scribe/live"
_SUBPROTOCOL = Subprotocol("live-asr")


class ZoomSTTProvider(WebSocketSTTProvider):
    """Zoom Scribe streaming STT provider."""

    _SAMPLE_RATE = 16000
    # Zoom asked for one session at a time against Scribe Live.
    _SINGLE_CONNECTION = True

    def __init__(self, settings: Settings, model: str = "scribe") -> None:
        super().__init__(settings, model)
        self._api_key = self._require_secret("zoom_api_key")

    @property
    def name(self) -> str:
        return "zoom"

    async def _connect(self, sample_rate: int) -> AbstractAsyncContextManager[Any]:
        return ws_client.connect(
            _WS_URL,
            subprotocols=[_SUBPROTOCOL],
            additional_headers={"Authorization": f"Bearer {self._api_key.get_secret_value()}"},
        )

    def _zoom_model(self) -> str:
        # Registry ids are "scribe" and "scribe-pro"; Zoom's are zoom-scribe-en[-pro].
        base, _, tier = self._model.partition("-")
        return f"zoom-{base}-en" + (f"-{tier}" if tier else "")

    async def _open(self, ws: Any, tx: Transcription, sample_rate: int) -> None:
        await ws.send(
            json.dumps(
                {
                    "type": "session.update",
                    "config": {"language": "en-US", "model": self._zoom_model()},
                    "audio": {"format": "pcm16"},
                    # Scribe's own VAD is off; the commit below ends the turn.
                    "turn_detection": {"type": "none"},
                }
            )
        )

    async def _end_audio(self, ws: Any, tx: Transcription) -> None:
        await self._send_and_wait(ws, json.dumps({"type": "input_audio_buffer.commit"}), tx)
        await ws.send(json.dumps({"type": "session.close"}))

    def _on_message(self, msg: Any, now: float, tx: Transcription) -> bool:
        msg_type = msg.get("type")

        if msg_type == "error":
            error: dict[str, Any] = msg.get("error") or {}
            if not error.get("fatal"):
                self._log.warning("zoom_stt_warning", msg=msg)
                return False
            code = error.get("code")
            tx.fail(str(error.get("message") or f"Zoom Scribe error (code {code})"))
            self._log.warning("zoom_stt_error", msg=msg)
            return True

        if msg_type == "transcription.completed":
            # Deltas are ignored: an interim must never count as a first token.
            text = str(msg.get("transcript", "")).strip()
            if text:
                tx.final(text, now)
            else:
                tx.final_event.set()
            return False

        return bool(msg_type == "session.closed")
