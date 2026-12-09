# Copyright 2026 The Coval Benchmarks Authors
# SPDX-License-Identifier: Apache-2.0

"""Gladia real-time STT provider (Solaria-1 and Solaria-3).

The only STT provider here that needs an HTTP step before streaming: a POST to
/v2/live returns a pre-authorized WebSocket URL, so auth rides the POST, not the
socket. Solaria-3 runs on Gladia Connect, a separate host with its own keys.
"""

from __future__ import annotations

import asyncio
import json
from contextlib import AbstractAsyncContextManager
from contextvars import ContextVar
from typing import Any

import httpx
import websockets.asyncio.client as ws_client

from coval_bench.config import Settings
from coval_bench.providers.base import TranscriptionResult
from coval_bench.providers.stt._streaming import Transcription, WebSocketSTTProvider

_CLOUD_URL = "https://api.gladia.io"
_CONNECT_URL = "https://eu.api.gladia.io"
_ENDPOINTING_S = 0.05  # Gladia's accepted floor
_INIT_TIMEOUT_S = 10.0
_LOOKUP_ATTEMPTS = 3
_LOOKUP_RETRY_S = 10.0

_session_id: ContextVar[str | None] = ContextVar("gladia_session_id", default=None)


class GladiaSTTProvider(WebSocketSTTProvider):
    """Gladia real-time STT provider."""

    _PARTIAL_FALLBACK = "longest"

    def __init__(self, settings: Settings, model: str = "solaria-1") -> None:
        super().__init__(settings, model)
        self._uses_connect = model.startswith("solaria-3")
        self._base_url = _CONNECT_URL if self._uses_connect else _CLOUD_URL
        self._api_key = self._require_secret(
            "gladia_connect_api_key" if self._uses_connect else "gladia_api_key"
        )

    @property
    def name(self) -> str:
        return f"gladia-{self._model}"

    async def _connect(self, sample_rate: int) -> AbstractAsyncContextManager[Any]:
        config: dict[str, Any] = {
            "encoding": "wav/pcm",
            "bit_depth": 16,
            "sample_rate": sample_rate,
            "channels": 1,
            "model": self._model,
            "endpointing": _ENDPOINTING_S,
            "language_config": {"languages": ["en"], "code_switching": False},
            "messages_config": {"receive_partial_transcripts": True},
        }
        async with httpx.AsyncClient(timeout=_INIT_TIMEOUT_S) as client:
            resp = await client.post(
                f"{self._base_url}/v2/live", headers=self._auth_headers(), json=config
            )
        if resp.status_code >= 400:
            raise RuntimeError(
                f"Gladia session init failed (HTTP {resp.status_code}): {resp.text[:200]}"
            )
        body: dict[str, Any] = resp.json()
        url = body.get("url")
        if not url:
            raise RuntimeError("Gladia session init returned no WebSocket URL")
        if body.get("warnings"):
            self._log.warning("gladia_init_warnings", warnings=body["warnings"])
        _session_id.set(body.get("id"))
        return ws_client.connect(str(url))

    def _auth_headers(self) -> dict[str, str]:
        return {"x-gladia-key": self._api_key.get_secret_value()}

    async def _transcribe(
        self,
        audio_data: bytes,
        sample_rate: int,
        realtime_resolution: float,
        result: TranscriptionResult,
    ) -> None:
        _session_id.set(None)
        await super()._transcribe(audio_data, sample_rate, realtime_resolution, result)
        if self._uses_connect and result.error is None:
            result.error = await self._served_model_mismatch()

    async def _served_model_mismatch(self) -> str | None:
        """Connect swaps model or profile when capacity is short; report it if it did."""
        session_id = _session_id.get()
        if session_id is None:
            return "Gladia session init returned no id"
        served: Any = None
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                # The served list is briefly empty right after the session closes.
                for attempt in range(_LOOKUP_ATTEMPTS):
                    if attempt:
                        await asyncio.sleep(_LOOKUP_RETRY_S)
                    resp = await client.get(
                        f"{self._base_url}/v2/live/{session_id}", headers=self._auth_headers()
                    )
                    if resp.status_code >= 400:
                        return (
                            f"Gladia session lookup failed (HTTP {resp.status_code}): "
                            f"{resp.text[:200]}"
                        )
                    served = (resp.json().get("models") or {}).get("served")
                    if served:
                        break
        except httpx.HTTPError as exc:
            return f"Gladia session lookup failed: {str(exc) or type(exc).__name__}"
        if (
            isinstance(served, list)
            and len(served) == 1
            and isinstance(served[0], dict)
            and served[0].get("reason") == "requested"
            and served[0].get("profile") is None
        ):
            return None
        return f"Gladia served a different model than {self._model}: {served}"

    async def _end_audio(self, ws: Any, tx: Transcription) -> None:
        # Stop streaming; the server flushes pending finals and closes (1000).
        await ws.send(json.dumps({"type": "stop_recording"}))

    def _on_message(self, msg: Any, now: float, tx: Transcription) -> bool:
        msg_type: str = msg.get("type", "")
        if msg_type == "error":
            tx.fail(str(msg.get("message") or msg.get("error") or msg))
            self._log.warning("gladia_stt_error", msg=msg)
            return True
        if msg_type != "transcript":
            return False

        data: dict[str, Any] = msg.get("data") or {}
        utterance: dict[str, Any] = data.get("utterance") or {}
        transcript = str(utterance.get("text", "")).strip()
        if not transcript:
            return False

        tx.partial(transcript, now)
        if data.get("is_final"):
            tx.final(transcript, now)
        return False
