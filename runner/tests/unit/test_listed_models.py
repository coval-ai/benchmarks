# Copyright 2026 The Coval Benchmarks Authors
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for reading the published model list."""

from __future__ import annotations

from typing import Any

import pytest

from coval_bench.listed_models import parse_listed_models, read_listed_models
from coval_bench.registries.models import Orchestration


def _entry(name: str = "model-a", **registry: Any) -> dict[str, Any]:
    return {
        "provider": "acme",
        "name": name,
        "registry": {"architecture": "speech-to-speech", **registry},
    }


def test_a_valid_entry_parses_with_the_harness_default() -> None:
    models, problems = parse_listed_models({"s2s": [_entry()]})
    assert problems == []
    assert models[0].registry.orchestration is Orchestration.HARNESS


def test_a_bad_entry_is_a_problem_and_the_rest_still_parse() -> None:
    no_architecture = {"provider": "acme", "name": "secret-b", "registry": {}}
    unknown_field = _entry("secret-c", display_name="Secret C")
    models, problems = parse_listed_models({"s2s": [_entry(), no_architecture, unknown_field]})
    assert [model.name for model in models] == ["model-a"]
    assert problems == [
        "s2s[1].registry.architecture: missing",
        "s2s[2].registry: unknown field",
    ]
    assert not any("secret" in problem or "acme" in problem for problem in problems)


def test_a_problem_never_repeats_a_key_or_an_entry_that_is_not_a_table() -> None:
    misnested = {**_entry(), "secret-model": {}}
    _, problems = parse_listed_models({"s2s": [misnested, "secret-text"]})
    assert problems == ["s2s[0]: unknown field", "s2s[1]: model_type"]


@pytest.mark.parametrize("raw", [{}, {"s2s": {}}, []])
def test_a_list_without_s2s_entries_is_refused(raw: object) -> None:
    with pytest.raises(ValueError, match="no s2s list"):
        parse_listed_models(raw)


def test_an_address_that_is_not_a_bucket_path_is_refused_without_repeating_it() -> None:
    with pytest.raises(ValueError) as caught:
        read_listed_models("gs://bucket-only")
    assert "bucket-only" not in str(caught.value)
