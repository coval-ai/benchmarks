# Copyright 2026 The Coval Benchmarks Authors
# SPDX-License-Identifier: Apache-2.0
"""Semantic WER on the scripted-lines annotations: form changes pass, meaning changes fail."""

from __future__ import annotations

from importlib.resources import files

import pytest

from coval_bench.metrics.semantic_wer import SemanticAnnotationSet, compute_semantic_wer

ANNOTATIONS = SemanticAnnotationSet.model_validate_json(
    files("coval_bench.datasets.semantic").joinpath("scripted-lines-v1.json").read_text()
)


def score(sample_id: str, hypothesis: str) -> dict[str, str]:
    sample = ANNOTATIONS.sample(sample_id)
    result = compute_semantic_wer(sample.reference, hypothesis, sample.semantic_units)
    return {unit.unit_id: unit.outcome for unit in result.unit_scores}


@pytest.mark.parametrize(
    ("sample_id", "hypothesis"),
    [
        (
            "l1-date-time",
            "Hi, I'm calling to reschedule my appointment from Tuesday the 14th to Friday the 17th"
            " at 3:30 PM.",
        ),
        (
            "l1-date-time",
            "Hi, I'm calling to reschedule my appointment from Tuesday the 14th to Friday the 17th"
            " at 3:30 p.m.",
        ),
        (
            "l2-digits-phone",
            "My account number is 47291830, and the phone number on file is 415-555-0192.",
        ),
        (
            "l2-digits-phone",
            "My account number is four seven two nine one eight three zero, and the phone number on"
            " file is four one five five five five zero one nine two.",
        ),
        (
            "l2-digits-phone",
            "My account number is 4729 1830, and the phone number on file is (415) 555-0192.",
        ),
        ("l3-spelled-name", "My name is Siobhan Okonkwo, that's S I O B H A N."),
        ("l3-spelled-name", "My name is Siobhan Okonkwo, that's SIOBHAN."),
        (
            "l4-address",
            "I live at twelve eighty-four Wellington Avenue, apartment six B, Sacramento,"
            " California, nine five eight one four.",
        ),
        ("l4-address", "I live at 1284 Wellington Ave, Apt 6B, Sacramento, CA 95814."),
        ("l5-money-negation", "I was charged $249.99, but I only ordered 1 item, not 2."),
        (
            "l6-plain-request",
            "Please cancel the extra subscription. I do not want it to renew next month.",
        ),
        ("l7-alphanumeric-id", "My confirmation code is K 7 Q 42 ZB."),
        ("l7-alphanumeric-id", "My confirmation code is K seven Q dash four two Z B."),
        ("l7-alphanumeric-id", "My confirmation code is K seven Q forty two zed B."),
        (
            "l1-date-time",
            "Hi, I'm calling to reschedule my appointment from Tuesday 14 to Friday 17 at 3:30 PM.",
        ),
    ],
)
def test_same_meaning_in_another_form_scores_no_errors(sample_id: str, hypothesis: str) -> None:
    outcomes = score(sample_id, hypothesis)
    assert all(outcome == "correct" for outcome in outcomes.values()), outcomes


@pytest.mark.parametrize(
    ("sample_id", "hypothesis", "wrong_unit"),
    [
        (
            "l1-date-time",
            "Hi, I'm calling to reschedule my appointment from Tuesday the 14th to Friday the 17th"
            " at 3:13 PM.",
            "time",
        ),
        (
            "l2-digits-phone",
            "My account number is 47291880, and the phone number on file is 415-555-0192.",
            "account",
        ),
        (
            "l2-digits-phone",
            "My account number is 47291830, and the phone number on file is 415-555-192.",
            "phone",
        ),
        ("l3-spelled-name", "My name is Shavon Okonkwo, that's S-I-O-B-H-A-N.", "first-name"),
        (
            "l4-address",
            "I live at 1284 Wellington Avenue, apartment 6D, Sacramento, California, 95814.",
            "unit",
        ),
        (
            "l5-money-negation",
            "I was charged $249.99, but I only ordered one item, not too.",
            "not-two",
        ),
        (
            "l5-money-negation",
            "I was charged $259.99, but I only ordered one item, not two.",
            "amount",
        ),
        (
            "l6-plain-request",
            "Please cancel the extra subscription. I want it to renew next month.",
            "dont-want",
        ),
        ("l7-alphanumeric-id", "My confirmation code is K7Q-42VB.", "code"),
    ],
)
def test_meaning_change_is_a_core_error_on_that_unit(
    sample_id: str, hypothesis: str, wrong_unit: str
) -> None:
    outcomes = score(sample_id, hypothesis)
    assert outcomes[wrong_unit] != "correct"
    assert all(
        outcome == "correct" for unit_id, outcome in outcomes.items() if unit_id != wrong_unit
    ), outcomes
