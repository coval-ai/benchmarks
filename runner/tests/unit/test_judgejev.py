# Copyright 2026 The Coval Benchmarks Authors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, cast

import pytest
from typesafe_sdk import AsyncTypeSafeClient

from coval_bench.metrics import compute_judgejev
from coval_bench.metrics.judgejev import find_differences

_REF = "please cancel my card before the fifth"
_HYP = "Please cancel my car before fifth, um"


class _Jev:
    def __init__(self, *probabilities: float) -> None:
        self.probabilities = probabilities
        self.requests: list[dict[str, Any]] = []

    async def system_one(self, **request: Any) -> Any:
        self.requests.append(request)
        nouls = {f"c{i}": SimpleNamespace(noul=p) for i, p in enumerate(self.probabilities)}
        return SimpleNamespace(nouls=nouls)

    @property
    def client(self) -> AsyncTypeSafeClient:
        return cast(AsyncTypeSafeClient, self)


def test_adjacent_edits_merge_into_one_difference() -> None:
    words, differences = find_differences(
        "the butterfly flew off", "the but the fly flew of course"
    )
    assert words == 4
    assert [(d.reference_words, d.transcript_words, d.weight) for d in differences] == [
        ("butterfly", "but the fly", 3),
        ("off", "of course", 2),
    ]
    assert differences[0].where_in_reference == "the [butterfly] flew off"


async def test_differences_count_by_jevs_probability() -> None:
    jev = _Jev(0.9, 0.4)
    errors, reference_words = await compute_judgejev(_REF, _HYP, client=jev.client)
    (request,) = jev.requests
    assert [c["reference_words"] for c in request["state"]["changes"]] == ["card", "the"]
    assert request["questions"].keys() == {"c0", "c1"}
    assert (errors, reference_words) == (pytest.approx(1.3), 7)


@pytest.mark.parametrize(
    ("ref", "hyp", "errors"),
    [("hello world", "Hello, world.", 0), ("hello world", "", 2), ("", "", 0)],
)
async def test_jev_is_not_asked_without_two_texts_to_compare(
    ref: str, hyp: str, errors: int
) -> None:
    jev = _Jev()
    assert (await compute_judgejev(ref, hyp, client=jev.client))[0] == errors
    assert jev.requests == []
