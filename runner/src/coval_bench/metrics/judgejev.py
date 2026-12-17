# Copyright 2026 The Coval Benchmarks Authors
# SPDX-License-Identifier: Apache-2.0
"""JudgeJev: word errors that would change how a voice agent understands the speaker.

The normalizer and alignment WER uses find every place the transcript differs
from the reference. TypeSafe's Jev model then answers one yes/no question per
difference, and each difference counts by how likely Jev thinks it matters, over
the reference words. Jev never produces a score: it only weighs the differences.
"""

from __future__ import annotations

from dataclasses import dataclass

import jiwer
from pydantic import BaseModel
from typesafe_sdk import AsyncTypeSafeClient, Noul

from coval_bench.metrics.wer import NORM_VERSION, normalize_text

# Pinned: a floating alias would move scores without a code change.
JEV_MODEL = "jev-1.14.0"
_RULES_VERSION = "1"
JUDGEJEV_VERSION = f"{NORM_VERSION}/{JEV_MODEL}/{_RULES_VERSION}"

_CONTEXT_WORDS = 3
_TIMEOUT_S = 10.0

_INSTRUCTIONS = (
    "`reference` is what a speaker actually said and `transcript` is a speech-to-text system's "
    "output for the same audio. `changes[{index}]` is one place where they differ: "
    "`reference_words` became `transcript_words` (an empty string means nothing was there). "
    "Judge only this one difference, in the context of the whole sentence. Does it change what "
    "the speaker asked for or stated, so that a voice agent acting on the transcript would do "
    "or say something different?"
)
_YES = (
    "The transcript says something different from what was spoken: a different word with a "
    "different meaning (card -> car, left -> right, games -> gangs), a different number or "
    "amount (fifteen -> fifty), a different person or place, a name that became a different "
    "name or was garbled into something that sounds different (Liggins -> Wiggins, Solanki -> "
    "Salanki, Lafasto -> Lefaso), a dropped or added negation, content that is missing or "
    "invented, or words turned into nonsense. A real word replaced by a different word or by a "
    "non-word also counts, even when only a letter or two differs (plans -> plants, inspires -> "
    "requires, hamburger -> hamburg, while -> well), and so does any added or removed 'not'. "
    "If the transcript's version is not a recognizable word at all (earthquakes -> eartsekes, "
    "warranty -> waryty, description -> descrinon), count it: the transcriber did not get the "
    "word, even if a reader could guess it."
)
_NO = (
    "The transcript says the same thing. This covers formatting, punctuation, hyphenation and "
    "compounding (dragon flies -> dragonflies); digits versus number words; contractions; "
    "fillers, stutters and repeated words; real spelling variants that are pronounced the "
    "same, of the same word (flak -> flack) or the same name (Layton -> Leighton, Allison -> "
    "Alison, Karl -> Carl), but not names that sound different; singular versus plural and "
    "possessives (friend -> friends); verb tense or form (had -> has, survived -> survive, "
    "easier -> easy); and dropped, added or swapped articles and small function words (the -> "
    "a, a missing 'the' or 'have') when the sentence still means the same. Also harmless: a "
    "word missing from the very end of a sentence that is already cut off mid-thought; a "
    "restated equivalent that was left out (80 kilometers 50 miles -> 80 kilometers); and a "
    "near-synonym that leaves the request or statement the same (grants insight -> provides "
    "insight)."
)


class Difference(BaseModel):
    """One run of words where the normalized transcript departs from the reference."""

    reference_words: str
    transcript_words: str
    where_in_reference: str
    # What WER charges for this span.
    weight: int


@dataclass
class _Span:
    """Word bounds of one run of adjacent edits, in the reference and in the transcript."""

    ref_start: int
    ref_end: int
    hyp_start: int
    hyp_end: int
    weight: int = 0


def find_differences(reference: str, hypothesis: str) -> tuple[int, list[Difference]]:
    """Reference word count and the differing spans, adjacent edits merged into one."""
    ref = normalize_text(reference).split()
    hyp = normalize_text(hypothesis).split()
    if not ref or not hyp:
        words = hyp or ref
        if not words:
            return 0, []
        joined = " ".join(words)
        missing = Difference(
            reference_words=joined if ref else "",
            transcript_words=joined if hyp else "",
            where_in_reference=f"[{joined if ref else ''}]",
            weight=len(words),
        )
        return len(ref), [missing]

    spans: list[_Span] = []
    current: _Span | None = None
    for chunk in jiwer.process_words(" ".join(ref), " ".join(hyp)).alignments[0]:
        if chunk.type == "equal":
            current = None
            continue
        size = max(chunk.ref_end_idx - chunk.ref_start_idx, chunk.hyp_end_idx - chunk.hyp_start_idx)
        if current is None:
            current = _Span(
                chunk.ref_start_idx, chunk.ref_end_idx, chunk.hyp_start_idx, chunk.hyp_end_idx
            )
            spans.append(current)
        current.ref_end, current.hyp_end = chunk.ref_end_idx, chunk.hyp_end_idx
        current.weight += size

    differences = []
    for span in spans:
        words = " ".join(ref[span.ref_start : span.ref_end])
        before = " ".join(ref[max(0, span.ref_start - _CONTEXT_WORDS) : span.ref_start])
        after = " ".join(ref[span.ref_end : span.ref_end + _CONTEXT_WORDS])
        differences.append(
            Difference(
                reference_words=words,
                transcript_words=" ".join(hyp[span.hyp_start : span.hyp_end]),
                where_in_reference=f"{before} [{words}] {after}".strip(),
                weight=span.weight,
            )
        )
    return len(ref), differences


async def compute_judgejev(
    reference: str, hypothesis: str, *, client: AsyncTypeSafeClient
) -> tuple[float, int]:
    """Weighted errors and reference words for one transcript.

    Each difference counts its WER word count times Jev's probability that it matters.
    Jev is only asked when both sides have words and they differ: identical text has
    nothing to judge, and an empty side is wrong in full.
    """
    reference_words, differences = find_differences(reference, hypothesis)
    one_side_empty = not normalize_text(reference) or not normalize_text(hypothesis)
    if not differences or one_side_empty:
        return float(sum(d.weight for d in differences)), reference_words
    response = await client.system_one(
        state={
            "reference": reference,
            "transcript": hypothesis,
            "changes": [d.model_dump(exclude={"weight"}) for d in differences],
        },
        questions={
            f"c{index}": Noul(
                instructions=_INSTRUCTIONS.replace("{index}", str(index)),
                criteria={"true": _YES, "false": _NO},
            )
            for index in range(len(differences))
        },
        model=JEV_MODEL,
        timeout=_TIMEOUT_S,
    )
    errors = sum(d.weight * response.nouls[f"c{index}"].noul for index, d in enumerate(differences))
    return errors, reference_words
