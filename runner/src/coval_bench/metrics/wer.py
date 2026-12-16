# Copyright 2026 The Coval Benchmarks Authors
# SPDX-License-Identifier: Apache-2.0
"""Word Error Rate computation.

Text normalization is delegated to ``whisper_normalizer``'s
``EnglishTextNormalizer``, the de facto standard for published WER; the DP
edit-distance is delegated to ``jiwer`` for correctness and speed.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Literal

import jiwer
from pydantic import BaseModel
from coval_bench.metrics.english_normalizer import EnglishTextNormalizer

# Bumped on any behavioural change to normalization; surfaced on ``WERResult``
# so a result row can be attributed to the revision that produced it.
# Documented in ``docs/methodology.md`` and ADR-021.
NORM_VERSION: Literal["6"] = "6"

# ---------------------------------------------------------------------------
# Public data models
# ---------------------------------------------------------------------------


class WERResult(BaseModel):
    wer: float
    wer_percentage: float
    normalized_reference: str
    normalized_hypothesis: str
    substitutions: int
    deletions: int
    insertions: int
    reference_words: int
    norm_version: Literal["6"] = NORM_VERSION

    @property
    def error_counts(self) -> dict[str, int]:
        return {
            "wer_substitutions": self.substitutions,
            "wer_deletions": self.deletions,
            "wer_insertions": self.insertions,
            "wer_reference_words": self.reference_words,
        }


# ---------------------------------------------------------------------------
# Normalization
# ---------------------------------------------------------------------------

_normalizer = EnglishTextNormalizer()

_PARENTHESES = re.compile(r"[()]")
_ELLIPSIS = re.compile(r"…|\.(?:\s*\.)+")
_INITIALISM = re.compile(r"(?<![A-Za-z])(?:[A-Za-z]\.)+[A-Za-z]?(?![A-Za-z])")
_OCLOCK = re.compile(r"\s*\bo'?clock\b", re.IGNORECASE)
_CLOCK_TIME = re.compile(r"\b(\d{1,2}):(\d{2})\b")
_DOTTED_CLOCK_TIME = re.compile(
    r"(?<![$£€.\d])\b(\d{1,2})\.(\d{2})(?=\s*[ap]\.?\s?m\b)", re.IGNORECASE
)
_SPLIT_MERIDIEM = re.compile(r"(?<=\d) ([ap]) m\b")

_SMALL_NUMBER_WORDS = (
    "one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|"
    "sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety"
)
# the whisper normalizer glues digits onto a following spelled-out number
_DIGITS_THEN_NUMBER_WORD = re.compile(
    rf"(?<=\d)[,\s]+(?=(?:{_SMALL_NUMBER_WORDS})\b)", re.IGNORECASE
)

# Equivalent spellings, applied after normalization. Add to this as new ones turn up.
_VARIANTS = {
    "ok": "okay",
    "cannot": "can not",
    "all right": "alright",
    "adviser": "advisor",
    "mosquitos": "mosquitoes",
    "e mail": "email",
    "wi fi": "wifi",
    "t shirt": "tshirt",
    "re key": "rekey",
    "pre registration": "preregistration",
    "co operatively": "cooperatively",
    "inter relationships": "interrelationships",
    "micro expressions": "microexpressions",
    "non stick": "nonstick",
    "non stop": "nonstop",
    "non verbal": "nonverbal",
    "non fiction": "nonfiction",
    "team work": "teamwork",
    "no where": "nowhere",
    "dragon flies": "dragonflies",
    "tuna fish": "tunafish",
    "life cycle": "lifecycle",
    "south west": "southwest",
    "health care": "healthcare",
    "skin care": "skincare",
    "smart watch": "smartwatch",
    "light bulb": "lightbulb",
    "push ups": "pushups",
    "ride share": "rideshare",
    "story book": "storybook",
    "fire fighting": "firefighting",
    "tie break": "tiebreak",
    "ave": "avenue",
    "rd": "road",
    "blvd": "boulevard",
    "millimeters": "mm",
    "millimeter": "mm",
}
_VARIANT = re.compile(r"\b(?:" + "|".join(map(re.escape, _VARIANTS)) + r")\b")

# The whisper normalizer drops leading zeros ("0042" -> "42") and reads any lone "o" as
# zero, so we hide those tokens from it as placeholder words and put them back after.
_LEADING_ZERO = re.compile(r"(?<![\d.,:])0[0-9]+(?![0-9]|[.,:][0-9])")
_LONE_O = re.compile(r"(?<![\w'])(?<!\w\.)o(?!\w|\.\w|'clock)", re.IGNORECASE)
_NUMBER = r"(?:\d+|zero|one|two|three|four|five|six|seven|eight|nine|oh|o)"
_NUMBER_BEFORE = re.compile(rf"(?<![\w']){_NUMBER}[\s.,-]*$", re.IGNORECASE)
_NUMBER_AFTER = re.compile(rf"[\s.,-]*{_NUMBER}(?![\w'])", re.IGNORECASE)
_KEPT = re.compile(r"qqkept([a-k]+)qq")
_KEPT_CODE = "abcdefghijk"

# Spoken digits come out of the whisper normalizer as one number, so a written phone
# number is joined to match.
_PHONE = re.compile(
    r"(?<![\d.,-])(?:\(\d{3}\)\s*|\d{3}[-.\s])\d{3}[-.\s]\d{4}(?!\d|[.,-]\d)"
    r"|(?<![\d.,-])\d{3}-\d{4}(?!\d|[.,-]\d)"
)
# ... and so are single digits written apart ("4 0 5", "4 O 5", "4, oh, 5").
_DIGIT = r"(?:[0-9]|o|oh)"
_DIGIT_RUN = re.compile(rf"(?<![\w.,'-]){_DIGIT}(?:\s+{_DIGIT})+(?![\w'-]|[.,]\d)", re.IGNORECASE)
_DIGIT_RUN_GAP = re.compile(r"\s+")
# The whisper normalizer also joins numbers across commas ("one, two, and three" -> "12 and 3").
# A comma between numbers splits them, unless both are single digits (an ID read out one by
# one), and every comma in a list ending in "and"/"or" splits.
_SINGLE_DIGIT = re.compile(
    r"[0-9]|zero|oh|o|one|two|three|four|five|six|seven|eight|nine", re.IGNORECASE
)
_ANY_NUMBER = rf"(?:[0-9]+|zero|oh|o|{_SMALL_NUMBER_WORDS}|hundred|thousand|million)"
_NUMBER_LIST = re.compile(
    rf"\b{_ANY_NUMBER}(?:,\s+{_ANY_NUMBER})*,?\s+(?:and|or)\s+{_ANY_NUMBER}\b", re.IGNORECASE
)
_NUMBER_COMMA = re.compile(rf"\b({_ANY_NUMBER}),\s+(?=({_ANY_NUMBER})\b)", re.IGNORECASE)
_BREAK = "\x00"
_SPOKEN_PHONE = re.compile(r"\b([0-9]{3}) ([0-9]{3}) ([0-9]{4})\b")
# The whisper normalizer reads "st" and "dr" as titles; after a street name they're streets.
_ST_DR = re.compile(r"\b(st|dr)\b\.?", re.IGNORECASE)
# A street name is a capitalized word not starting a sentence, or follows a house number.
_STREET_NAME_BEFORE = re.compile(r"(?:(?<=[^.!?\s]\s)[A-Z][\w']*|\b[0-9][\w']*(?:\s+[\w']+)?)\s+$")
_NAME_AFTER = re.compile(r"\s*[A-Z]")
_STREET = {"st": "street", "dr": "drive"}
# ... and deletes "mm" as a filler, which after a number is millimeters.
_MILLIMETERS = re.compile(r"\s*\bmm\b", re.IGNORECASE)
_NUMBER_BEFORE_MM = re.compile(
    rf"(?:[0-9]|\b(?:zero|{_SMALL_NUMBER_WORDS}|hundred|thousand|half))$", re.IGNORECASE
)


def _join_initialism(match: re.Match[str]) -> str:
    letters = match.group(0).replace(".", "")
    return letters if len(letters) > 1 else match.group(0)


def _join_clock_time(match: re.Match[str]) -> str:
    hour, minute = match.groups()
    return hour if minute == "00" else hour + minute


def _kept(token: str) -> str:
    return " qqkept" + "".join(_KEPT_CODE["0123456789o".index(c)] for c in token) + "qq "


def _keep_letter_o(match: re.Match[str]) -> str:
    text = match.string
    if _NUMBER_BEFORE.search(text, 0, match.start()) or _NUMBER_AFTER.match(text, match.end()):
        return match.group(0)
    return _kept("o")


def _join_digits(match: re.Match[str]) -> str:
    digits = _DIGIT_RUN_GAP.split(match.group(0))
    if not any(digit.isdigit() for digit in digits):
        return match.group(0)
    return "".join(digit if digit.isdigit() else "0" for digit in digits)


def _millimeters(match: re.Match[str]) -> str:
    if _NUMBER_BEFORE_MM.search(match.string, 0, match.start()):
        return " millimeters"
    return match.group(0)


def _number_comma(match: re.Match[str]) -> str:
    if _SINGLE_DIGIT.fullmatch(match.group(1)) and _SINGLE_DIGIT.fullmatch(match.group(2)):
        return match.group(1) + " "
    return match.group(1) + f" {_BREAK} "


def _street(match: re.Match[str]) -> str:
    text = match.string
    if _STREET_NAME_BEFORE.search(text, 0, match.start()) and not _NAME_AFTER.match(
        text, match.end()
    ):
        return _STREET[match.group(1).lower()]
    return match.group(0)


def _restore_kept(match: re.Match[str]) -> str:
    return "".join("0123456789o"[_KEPT_CODE.index(c)] for c in match.group(1))


def normalize_text(text: str) -> str:
    """Canonical normalization: ``EnglishTextNormalizer`` plus our cleanup rules."""
    text = text.replace("’", "'")
    text = _PHONE.sub(lambda match: re.sub(r"\D", "", match.group(0)), text)
    text = _NUMBER_LIST.sub(lambda match: match.group(0).replace(",", f" {_BREAK}"), text)
    text = _NUMBER_COMMA.sub(_number_comma, text)
    text = _DIGIT_RUN.sub(_join_digits, text)
    text = _ST_DR.sub(_street, text)
    text = _MILLIMETERS.sub(_millimeters, text)
    text = _LONE_O.sub(_keep_letter_o, text)
    text = _LEADING_ZERO.sub(lambda match: _kept(match.group(0)), text)
    text = _PARENTHESES.sub(" ", text)
    text = _ELLIPSIS.sub(" ", text)
    text = _INITIALISM.sub(_join_initialism, text)
    text = _OCLOCK.sub("", text)
    text = _CLOCK_TIME.sub(_join_clock_time, text)
    text = _DOTTED_CLOCK_TIME.sub(_join_clock_time, text)
    words = [
        word
        for chunk in text.split(_BREAK)
        for part in _DIGITS_THEN_NUMBER_WORD.split(chunk)
        for word in _normalizer(part).split()
        if any(char.isalnum() for char in word)
    ]
    normalized = _KEPT.sub(_restore_kept, _SPLIT_MERIDIEM.sub(r" \1m", " ".join(words)))
    normalized = _SPOKEN_PHONE.sub(r"\1\2\3", normalized)
    return _VARIANT.sub(lambda match: _VARIANTS[match.group(0)], normalized)


# ---------------------------------------------------------------------------
# WER computation
# ---------------------------------------------------------------------------


def compute_wer(
    reference: str,
    hypothesis: str,
    *,
    normalizer: Callable[[str], str] | None = None,
) -> WERResult:
    """Compute Word Error Rate between *reference* and *hypothesis*.

    Args:
        reference: Ground-truth transcript.
        hypothesis: Predicted transcript.
        normalizer: Optional callable that replaces the default
            :func:`normalize_text` pipeline.

    Returns:
        :class:`WERResult` with ``wer`` in [0, ∞), ``wer_percentage``, the
        jiwer alignment counts, and both normalized strings.

    Notes:
        - Empty reference + empty hypothesis → ``wer == 0.0``.
        - Empty reference + non-empty hypothesis → ``wer`` is large (jiwer
          returns ``inf``; we cap at the hypothesis word count to keep the
          value finite and consistently comparable).
        - ``wer`` is a ratio, not a percentage; multiply by 100 for ``%``.
    """
    _norm = normalizer if normalizer is not None else normalize_text

    norm_ref = _norm(reference)
    norm_hyp = _norm(hypothesis)

    ref_words = norm_ref.split()
    hyp_words = norm_hyp.split()

    # Both empty → perfect match
    if not ref_words and not hyp_words:
        return WERResult(
            wer=0.0,
            wer_percentage=0.0,
            normalized_reference=norm_ref,
            normalized_hypothesis=norm_hyp,
            substitutions=0,
            deletions=0,
            insertions=0,
            reference_words=0,
        )

    # Empty reference with non-empty hypothesis: jiwer would return inf.
    # We return the insertion count / max(1, hyp_len) so callers always get
    # a finite float. (This matches the convention documented in test_wer.py.)
    if not ref_words:
        ins_count = len(hyp_words)
        empty_ref_wer = float(ins_count)
        return WERResult(
            wer=empty_ref_wer,
            wer_percentage=empty_ref_wer * 100.0,
            normalized_reference=norm_ref,
            normalized_hypothesis=norm_hyp,
            substitutions=0,
            deletions=0,
            insertions=ins_count,
            reference_words=0,
        )

    # jiwer is the sole alignment: the ratio and the S/I/D counts come from it.
    aligned = jiwer.process_words(norm_ref, norm_hyp)
    raw_wer: float = aligned.wer

    return WERResult(
        wer=raw_wer,
        wer_percentage=raw_wer * 100.0,
        normalized_reference=norm_ref,
        normalized_hypothesis=norm_hyp,
        substitutions=aligned.substitutions,
        deletions=aligned.deletions,
        insertions=aligned.insertions,
        reference_words=len(ref_words),
    )
