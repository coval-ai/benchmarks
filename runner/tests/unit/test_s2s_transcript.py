# Copyright 2026 The Coval Benchmarks Authors
# SPDX-License-Identifier: Apache-2.0
"""Who went silent in a call, read from Coval's transcript."""

from __future__ import annotations

from typing import Any

from coval_bench.s2s.transcript import SilentSide, who_went_silent


def _line(role: str, start: float | None, end: float | None) -> dict[str, Any]:
    return {"role": role, "content": "words", "start_offset": start, "end_offset": end}


def _hang_up(at: float | None) -> dict[str, Any]:
    return {"role": "tool", "name": "end_conversation", "content": "{}", "start_offset": at}


def test_the_agent_went_silent_when_the_caller_spoke_last() -> None:
    sim = {"transcript": [_line("assistant", 1, 5), _line("user", 6, 9), _hang_up(130)]}
    assert who_went_silent(sim) is SilentSide.AGENT


def test_the_caller_went_silent_when_the_agent_spoke_last() -> None:
    sim = {"transcript": [_line("user", 1, 4), _line("assistant", 5, 20), _hang_up(140)]}
    assert who_went_silent(sim) is SilentSide.CALLER


def test_a_line_the_caller_says_once_asked_to_hang_up_does_not_count() -> None:
    before = [_line("user", 1, 4), _line("assistant", 5, 20)]
    goodbye_after = [*before, _hang_up(140.2), _line("user", 140.8, 142.9)]
    goodbye_across = [*before, _line("user", 140.1, 142.9), _hang_up(140.2)]
    assert who_went_silent({"transcript": goodbye_after}) is SilentSide.CALLER
    assert who_went_silent({"transcript": goodbye_across}) is SilentSide.CALLER


def test_a_short_word_over_the_agent_still_makes_the_caller_the_last_speaker() -> None:
    sim = {"transcript": [_line("assistant", 12.7, 16.4), _line("user", 16.0, 17.9), _hang_up(136)]}
    assert who_went_silent(sim) is SilentSide.AGENT


def test_a_line_with_no_words_does_not_count_as_speaking() -> None:
    noise = {"role": "assistant", "content": " ", "start_offset": 40, "end_offset": 41}
    sim = {"transcript": [_line("assistant", 1, 5), _line("user", 6, 9), noise, _hang_up(130)]}
    assert who_went_silent(sim) is SilentSide.AGENT


def test_a_line_with_no_end_counts_from_its_start() -> None:
    sim = {"transcript": [_line("user", 1, 6), _line("assistant", 7, None), _hang_up(130)]}
    assert who_went_silent(sim) is SilentSide.CALLER


def test_the_hang_up_request_is_found_by_the_tool_named_in_its_content() -> None:
    asked = {"role": "tool", "content": '{"function": "end_conversation"}', "start_offset": 130}
    other = {"role": "tool", "content": '{"function": "silence_tool"}', "start_offset": 20}
    lines = [_line("assistant", 1, 5), _line("user", 6, 9)]
    assert who_went_silent({"transcript": [*lines, other, asked]}) is SilentSide.AGENT
    assert who_went_silent({"transcript": [*lines, other]}) is None


def test_a_malformed_transcript_gives_no_side() -> None:
    assert who_went_silent({"transcript": "words"}) is None
    assert who_went_silent({"transcript": [None, "words", _hang_up(130)]}) is None
    odd_role = {"role": [], "content": "words", "start_offset": 1, "end_offset": 5}
    assert who_went_silent({"transcript": [odd_role, _hang_up(130)]}) is None


def test_two_sides_finishing_at_the_same_moment_give_no_side() -> None:
    caller, agent = _line("user", 1, 5), _line("assistant", 2, 5)
    assert who_went_silent({"transcript": [caller, agent, _hang_up(130)]}) is None
    assert who_went_silent({"transcript": [agent, caller, _hang_up(130)]}) is None


def test_a_transcript_that_cannot_say_gives_no_side() -> None:
    lines = [_line("assistant", 1, 5), _line("user", 6, 9)]
    assert who_went_silent({}) is None
    assert who_went_silent({"transcript": lines}) is None
    assert who_went_silent({"transcript": [*lines, _hang_up(None)]}) is None
    assert who_went_silent({"transcript": [_hang_up(130)]}) is None
    untimed = [_line("assistant", None, None), _line("user", None, None), _hang_up(130)]
    assert who_went_silent({"transcript": untimed}) is None
