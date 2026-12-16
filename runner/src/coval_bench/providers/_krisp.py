# Copyright 2026 The Coval Benchmarks Authors
# SPDX-License-Identifier: Apache-2.0

"""Krisp session tokens and error frames, shared by the STT and TTS providers.

The API key never goes on a WebSocket: it mints a short-lived session token
over HTTP, scoped to one product, and only that token is sent.
"""

from __future__ import annotations

from typing import Any, Literal

import httpx
from pydantic import SecretStr

_TOKEN_URL = "https://api.developers.krisp.ai/v2/sdk/tokens/session"  # noqa: S105
_TOKEN_TTL_MIN = 5  # Krisp's floor
_TOKEN_TIMEOUT_S = 10.0


async def session_token(api_key: SecretStr, usage_type: Literal["stt", "tts"]) -> str:
    headers = {"Authorization": f"api-key {api_key.get_secret_value()}"}
    body = {"usage_type": usage_type, "expiration_ttl": _TOKEN_TTL_MIN}
    async with httpx.AsyncClient(timeout=_TOKEN_TIMEOUT_S) as client:
        resp = await client.post(_TOKEN_URL, headers=headers, json=body)
    if resp.status_code >= 400:
        raise RuntimeError(
            f"Krisp session token failed (HTTP {resp.status_code}): {resp.text[:200]}"
        )
    token = (resp.json().get("data") or {}).get("session_key")
    if not token:
        raise RuntimeError("Krisp session token response had no session_key")
    return str(token)


def error_message(msg: dict[str, Any]) -> str:
    error = msg.get("error") or {}
    detail = str(error.get("message") or error.get("code") or "Krisp error")
    request_id = msg.get("request_id")
    return f"{detail} (request_id={request_id})" if request_id else detail
