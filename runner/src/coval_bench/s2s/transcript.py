# Copyright 2026 The Coval Benchmarks Authors
# SPDX-License-Identifier: Apache-2.0

"""What Coval's transcript of a call says: the spoken turns, and who went silent."""

from __future__ import annotations

import json
from enum import StrEnum
from typing import Any, cast

_SPOKEN_ROLES = frozenset({"user", "assistant"})
_HANG_UP_REQUEST = "end_conversation"


class SilentSide(StrEnum):
    """The side that stopped talking in a call that went silent."""

    AGENT = "agent_went_silent"
    CALLER = "caller_went_silent"


def _messages(sim: dict[str, Any]) -> list[dict[str, Any]]:
    transcript = sim.get("transcript")
    if not isinstance(transcript, list):
        return []
    return [message for message in cast("list[object]", transcript) if isinstance(message, dict)]


def _asks_to_hang_up(message: dict[str, Any]) -> bool:
    """Whether a transcript record is the request for the caller to hang up. Coval names
    the tool on the record or inside its JSON content."""
    if message.get("role") != "tool":
        return False
    if message.get("name") == _HANG_UP_REQUEST:
        return True
    try:
        content = json.loads(message.get("content") or "")
    except (TypeError, ValueError):
        return False
    return isinstance(content, dict) and content.get("function") == _HANG_UP_REQUEST


def _offset_seconds(value: object) -> float | None:
    """A Coval transcript offset as float seconds, or ``None`` when absent/non-numeric."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def conversation_turns(sim: dict[str, Any]) -> list[dict[str, Any]]:
    """Spoken conversation as ``{index, role, content, start_offset, end_offset}`` turns.

    Only ``user`` (the persona) and ``assistant`` (the agent) messages are
    spoken. Coval's transcript also carries the persona's tool records — the
    ``end_conversation`` call arrives as ``role="tool"`` with raw JSON content —
    and those are dropped rather than rendered as a caller turn. Non-string
    content is skipped so a malformed message can't poison the manifest; an
    empty list means the transcript couldn't be resolved and the sample is
    treated as incomplete. ``start_offset``/``end_offset`` are full-recording
    positions in seconds (``None`` when Coval omits them) that the dashboard
    uses to sync the playhead to each turn.
    """
    turns: list[dict[str, Any]] = []
    for message in _messages(sim):
        role = message.get("role")
        content = message.get("content")
        if isinstance(role, str) and role in _SPOKEN_ROLES and isinstance(content, str):
            turns.append(
                {
                    "index": len(turns),
                    "role": role,
                    "content": content,
                    "start_offset": _offset_seconds(message.get("start_offset")),
                    "end_offset": _offset_seconds(message.get("end_offset")),
                }
            )
    return turns


def who_went_silent(sim: dict[str, Any]) -> SilentSide | None:
    """Who stopped talking in a call that was hung up for going silent, or ``None`` when
    the transcript can't say.

    It is the side that didn't finish the last line before the caller was asked to hang
    up. A line the caller says once asked doesn't count, and neither does one with no
    words. A line Coval gives no end for counts from its start. Two sides finishing at
    the same moment can't say.
    """
    asked_at = [
        offset
        for message in _messages(sim)
        if _asks_to_hang_up(message)
        if (offset := _offset_seconds(message.get("start_offset"))) is not None
    ]
    if not asked_at:
        return None
    finished = [
        (at, turn["role"])
        for turn in conversation_turns(sim)
        if turn["content"].strip()
        if (at := turn["start_offset"] if turn["end_offset"] is None else turn["end_offset"])
        is not None
        and at <= min(asked_at)
    ]
    if not finished:
        return None
    latest = max(at for at, _ in finished)
    last_speakers = {role for at, role in finished if at == latest}
    if len(last_speakers) > 1:
        return None
    return SilentSide.AGENT if "user" in last_speakers else SilentSide.CALLER
