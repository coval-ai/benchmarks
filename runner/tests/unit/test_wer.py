# Copyright 2026 The Coval Benchmarks Authors
# SPDX-License-Identifier: Apache-2.0
"""Golden-case tests for WER computation and the normalization pipeline."""

from __future__ import annotations

import pytest

from coval_bench.metrics.wer import (
    NORM_VERSION,
    WERResult,
    compute_wer,
    normalize_text,
)

# ---------------------------------------------------------------------------
# 20 golden WER cases
# Each entry: (id, ref, hyp, expected_wer_ratio, note)
# ---------------------------------------------------------------------------

_GOLDEN: list[tuple[int, str, str, float, str]] = [
    (1, "hello world", "hello world", 0.0, "identity"),
    (2, "", "", 0.0, "both empty"),
    (3, "hello", "", 1.0, "full deletion"),
    (4, "", "hello", 1.0, "empty ref — insertion count returned as finite WER"),
    (5, "hello world", "hello", 0.5, "one deletion"),
    (6, "hello world", "hello there", 0.5, "one substitution"),
    (7, "For orders over £500", "for orders over 500 pounds", 0.0, "currency + case"),
    (8, "twenty-four hours", "24 hours", 0.0, "hyphenated number"),
    (
        9,
        "December the fifteenth twenty twenty four",
        "december 15th 2024",
        0.25,
        "spoken date — 'the' deletion is the only error",
    ),
    (10, "don't worry", "do not worry", 0.0, "contraction expansion"),
    (11, "3:30 PM", "three thirty PM", 0.0, "clock time"),
    (12, "$347.89", "347 dollars and 89 cents", 0.0, "currency with cents"),
    (13, "the first second and third", "the 1st 2nd and 3rd", 0.0, "ordinals"),
    (14, "abc-def", "abc def", 0.0, "dehyphenation"),
    (15, "NUMBERED THIRTY SIX MEMBERS", "numbered 36 members", 0.0, "compound number"),
    (16, "hello world", "world hello", 1.0, "two substitutions"),
    (17, "a b c d", "a x c d", 0.25, "one substitution / 4-word ref"),
    (18, "a b c", "a b c d", 1 / 3, "one insertion"),
    (19, "a b c d e", "a b c", 0.4, "two deletions"),
    (20, "twenty-first of May", "21st of May", 0.0, "compound ordinal"),
]


@pytest.mark.parametrize(
    "case_id, ref, hyp, expected_wer, note",
    [(*row,) for row in _GOLDEN],
    ids=[f"case-{row[0]}" for row in _GOLDEN],
)
def test_golden_wer(case_id: int, ref: str, hyp: str, expected_wer: float, note: str) -> None:
    result = compute_wer(ref, hyp)
    assert isinstance(result, WERResult), f"case {case_id}: expected WERResult"
    assert result.wer == pytest.approx(expected_wer, rel=1e-6, abs=1e-9), (
        f"case {case_id} ({note}): got wer={result.wer!r}, expected {expected_wer!r}. "
        f"norm_ref={result.normalized_reference!r}, "
        f"norm_hyp={result.normalized_hypothesis!r}"
    )
    assert result.wer_percentage == pytest.approx(expected_wer * 100, rel=1e-6, abs=1e-9), (
        f"case {case_id}: wer_percentage mismatch"
    )


# ---------------------------------------------------------------------------
# normalize_text
# ---------------------------------------------------------------------------

_NORMALIZATION: list[tuple[str, str]] = [
    ("thirty six", "36"),
    ("one hundred twenty three", "123"),
    ("twenty twenty four", "2024"),
    ("nineteen eighty four", "1984"),
    ("fifty five thousand", "55000"),
    ("january twenty five", "january 25"),
    ("june twenty-second", "june 22nd"),
    ("3.5 million", "3500000"),
    ("three point five million", "3500000"),
    ("in 1969, 400 people left", "in 1969 400 people left"),
    ("50%", "50%"),
    ("fifty percent", "50%"),
    ("$3.50", "$3.50"),
    ("three dollars and fifty cents", "$3.50"),
    ("24-48 hours", "24 48 hours"),
    ("version 12.4.1", "version 12.4.1"),
    ("two among them", "2 among them"),
    ("twenty-four", "24"),
    ("don't worry", "do not worry"),
    ("um hello", "hello"),
    ("colour", "color"),
    ("“hello”", "hello"),
    ("naïve café", "naive cafe"),
    ("", ""),
    ("two fifteen pm", "215 pm"),
    ("2:15 PM", "215 pm"),
    ("3:30pm", "330 pm"),
    ("9:45AM", "945 am"),
    ("3:00pm", "3 pm"),
    ("THE KING'S EARS", "the kings ears"),
    ("someone's at the door", "someone is at the door"),
    ("it’s three o’clock", "it is 3"),
]


@pytest.mark.parametrize(("text", "expected"), _NORMALIZATION, ids=[t for t, _ in _NORMALIZATION])
def test_normalize_text(text: str, expected: str) -> None:
    assert normalize_text(text) == expected


_KNOWN_GAPS: list[tuple[str, str]] = [
    ("a hundred", "a 100"),
    ("John's going", "johns going"),
    ("100 USD", "100 usd"),
]


@pytest.mark.parametrize(("text", "expected"), _KNOWN_GAPS, ids=[t for t, _ in _KNOWN_GAPS])
def test_normalize_text_known_gaps(text: str, expected: str) -> None:
    assert normalize_text(text) == expected


def test_normalize_text_identical_round_trip() -> None:
    assert normalize_text("hello world") == normalize_text("hello world")


# ---------------------------------------------------------------------------
# Spec acceptance-criteria spot checks
# ---------------------------------------------------------------------------


def test_identity_wer_zero() -> None:
    assert compute_wer("hello world", "hello world").wer == 0.0


def test_wer_percentage_approx() -> None:
    result = compute_wer("a b c", "a x c")
    assert result.wer_percentage == pytest.approx(33.333, abs=0.01)


def test_norm_version() -> None:
    assert NORM_VERSION == "6"
    assert compute_wer("hello", "hello").norm_version == "6"


@pytest.mark.parametrize(
    "ref, hyp",
    [
        ("the um are not the um", "The, um, aren't the, uh..."),
        ("by 1976 thirty percent was restored", "By 1976, 30% was restored."),
        ("at five pm", "At 5:00 PM."),
        ("at 2:00 p.m. tomorrow", "at 2 p m tomorrow"),
        ("at one forty five p m", "At 1.45 p.m."),
        ("at five o'clock", "at 5"),
        ("nine forty", "9:40"),
        ("the us economy in 400 ad", "The U.S. economy in 400 A.D."),
        ("the performers hat", "The performer's hat."),
        ("it is okay", "It's OK."),
        ("teamwork", "team work"),
        ("eighty kilometers fifty miles inland", "80 kilometers (50 miles) inland."),
    ],
)
def test_formatting_variants_score_zero(ref: str, hyp: str) -> None:
    assert compute_wer(ref, hyp).wer == 0.0


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("415-555-0192", "4155550192"),
        ("account 0042", "account 0042"),
        ("S-I-O-B-H-A-N", "s i o b h a n"),
        ("the e o b and the p o s", "the e o b and the p o s"),
        ("O 1 9 2", "0192"),
        ("oh five", "05"),
        ("double o seven", "007"),
        ("08:00 AM", "8 am"),
        ("0.5 percent", "0.5%"),
        ("O.R.D. 24589", "ord 24589"),
        ("Assunção", "assuncao"),
        ("Mr. O'Connor", "mister o connor"),
        ("five o'clock", "5"),
        ("O4 passes", "0 4 passes"),
        ("unit 007 Rd", "unit 007 road"),
        ("the 4th and 5 th", "the 4th and 5th"),
        ("a 5 mm screw", "a 5 mm screw"),
        ("mm I see", "i see"),
        ("one, two, and three", "one 2 and 3"),
        ("room 5 twenty", "room 5 20"),
        ("00:15am", "15 am"),
    ],
)
def test_leading_zeros_and_letter_o(text: str, expected: str) -> None:
    assert normalize_text(text) == expected


@pytest.mark.parametrize(
    ("ref", "hyp", "expected_wer"),
    [
        ("code 0192", "code 192", 0.5),
        ("account 0042", "account 42", 0.5),
        ("account zero zero four two", "account 0042", 0.0),
        ("S-I-O-B-H-A-N", "S-I-0-B-H-A-N", 1 / 7),
        ("at eight am", "at 08:00 AM", 0.0),
    ],
)
def test_leading_zeros_and_letter_o_are_scored(ref: str, hyp: str, expected_wer: float) -> None:
    assert compute_wer(ref, hyp).wer == pytest.approx(expected_wer)


@pytest.mark.parametrize(
    ("ref", "hyp"),
    [
        ("call 415-555-0192", "call four one five five five five zero one nine two"),
        ("call (714) 555-6789", "call seven one four five five five six seven eight nine"),
        ("ACH trace 009-7716", "ACH trace zero zero nine seven seven one six"),
        ("123 Main St", "123 Main Street"),
        ("42 Oak Dr.", "42 Oak Drive"),
        ("5th Ave", "fifth avenue"),
        ("a 5 mm bolt", "a five millimeter bolt"),
        ("seeing Dr. Martinez", "seeing doctor Martinez"),
        ("in St. Peter's Square", "in Saint Peter's Square"),
        ("protection of, mm, like", "protection of like"),
    ],
)
def test_phone_numbers_streets_and_millimeters_score_zero(ref: str, hyp: str) -> None:
    assert compute_wer(ref, hyp).wer == 0.0


@pytest.mark.parametrize(
    "text", ["4 O 5", "4 0 5", "four oh five", "405", "4, oh, 5", "four, oh, five"]
)
def test_digit_runs_match_however_written(text: str) -> None:
    assert normalize_text(text) == "405"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("24-48 hours", "24 48 hours"),
        ("2-3 weeks", "2 3 weeks"),
        ("1,000 people", "1000 people"),
        ("5 30 pm", "5 30 pm"),
        ("123.4567", "123.4567"),
        ("account 0\uff12", "account 2"),
        ("Thanks Dr. smith", "thanks doctor smith"),
        ("123 main st", "123 main street"),
    ],
)
def test_normalizer_edge_cases(text: str, expected: str) -> None:
    assert normalize_text(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("sizes one, two, and three", "sizes one 2 and 3"),
        ("sizes 1, 2, and 3", "sizes one 2 and 3"),
        ("one, two or three", "one 2 or 3"),
        ("fifteen, nineteen forty", "15 1940"),
        ("sixty, seventy", "60 70"),
        ("it costs 1,000", "it costs 1000"),
    ],
)
def test_numbers_split_at_commas(text: str, expected: str) -> None:
    assert normalize_text(text) == expected


def test_listed_digits_are_not_joined() -> None:
    assert compute_wer("sizes 1, 2, and 3", "sizes 12 and 3").wer > 0
    assert compute_wer("sizes one, two, and three", "sizes 12 and 3").wer > 0


def test_phone_number_read_in_groups() -> None:
    spoken = "four one five, five five five, zero one nine two"
    assert compute_wer("415-555-0192", spoken).wer == 0.0


def test_spoken_number_before_mm() -> None:
    assert compute_wer("five mm", "5 mm").wer == 0.0


def test_adjacent_numbers_stay_separate() -> None:
    assert normalize_text("in 2020 five people") == "in 2020 5 people"


# ---------------------------------------------------------------------------
# alignment counts
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("case_id", "ref", "hyp", "expected_wer", "note"), _GOLDEN)
def test_counts_reproduce_wer(
    case_id: int, ref: str, hyp: str, expected_wer: float, note: str
) -> None:
    result = compute_wer(ref, hyp)
    errors = result.substitutions + result.deletions + result.insertions
    assert result.reference_words == len(result.normalized_reference.split())
    if result.reference_words:
        assert errors / result.reference_words == pytest.approx(result.wer)
    else:
        assert result.wer == float(errors)


def test_counts_by_type() -> None:
    result = compute_wer("a b c d", "a x c d e")
    assert (result.substitutions, result.deletions, result.insertions) == (1, 0, 1)
    assert result.error_counts == {
        "wer_substitutions": 1,
        "wer_deletions": 0,
        "wer_insertions": 1,
        "wer_reference_words": 4,
    }


def test_counts_empty_reference() -> None:
    result = compute_wer("", "hello there")
    assert result.reference_words == 0
    assert result.insertions == 2


# ---------------------------------------------------------------------------
# Custom normalizer
# ---------------------------------------------------------------------------


def test_custom_normalizer() -> None:
    result = compute_wer("Hello World", "hello world", normalizer=str.lower)
    assert result.wer == 0.0
