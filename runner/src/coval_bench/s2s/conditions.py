# Copyright 2026 The Coval Benchmarks Authors
# SPDX-License-Identifier: Apache-2.0
"""Which metrics each Coval caller condition carries.

A condition is one dataset id. ``required`` must be on the run or the run is a
fault; ``optional`` is written when present; anything named in neither is never
fetched, so its absence is silent rather than an alertable warning.

Dataset ids pair a family with a condition. The family is the Coval test set the
runs came from, so two sets' scenarios can never share a row key; the condition is
the caller persona's character within it.
"""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel

from coval_bench.registries import Benchmark, Metric

__all__ = [
    "ADHERENCE_SLUGS",
    "DATASET_ID",
    "DATASET_ID_BANK",
    "DATASET_ID_BANK_EXTRA_HARD",
    "DATASET_ID_BANK_HARD",
    "DATASET_ID_BANK_LOW",
    "DATASET_ID_BANK_MEDIUM",
    "DATASET_ID_DENTAL",
    "DATASET_ID_DENTAL_ACCENTED",
    "DATASET_ID_DENTAL_NOISY",
    "DATASET_ID_HAPPYPATH",
    "DATASET_ID_HAPPYPATH_ACCENTED",
    "DATASET_ID_HAPPYPATH_NOISY",
    "DATASET_ID_LLM_BANK",
    "DATASET_ID_LLM_DENTAL",
    "DATASET_ID_MULTITURN",
    "DATASET_ID_MULTITURN_NOISY",
    "DEFAULT_CONDITION",
    "FAMILY_BANK",
    "FAMILY_DENTAL",
    "FAMILY_HAPPYPATH",
    "FAMILY_LLM_BANK",
    "FAMILY_LLM_DENTAL",
    "FAMILY_MULTITURN",
    "HARNESS_SLUGS",
    "PLATFORM_SLUGS",
    "ROOMS",
    "SCENARIO_SLUGS",
    "TIERS",
    "Condition",
    "DatasetMetrics",
    "condition_for",
    "dataset_id_for",
    "pooled_dataset_id",
    "room_dataset_id",
    "scenario_dataset_id",
    "scenario_family",
]


class Condition(StrEnum):
    """One caller persona's character, independent of which test set ran it.

    ``SKIP`` marks a persona we know about and deliberately do not ingest, so the
    persona map can stay exhaustive — an *unmapped* persona faults instead of
    silently counting as clean.
    """

    CLEAN = "clean"
    NOISY = "noisy"
    ACCENTED = "accented"
    LOW = "low"
    MEDIUM = "medium"
    HARD = "hard"
    EXTRA_HARD = "extra_hard"
    QUIET_ROOM = "quiet-room"
    OFFICE_DESK = "office-desk"
    LANDLINE_WITH_AIR_CONDITIONER = "landline-with-air-conditioner"
    SKIP = "skip"


# The Coval test sets we ingest, as dataset-id prefixes. Their case counts differ
# by design: the shared set runs 15 cases across two clean voices and aggregates
# them, the happy-path set runs 30 across one, so the clean condition carries the
# same 30 conversations either way.
FAMILY_MULTITURN = "s2s-multiturn"  # customer-service, the shared board
FAMILY_HAPPYPATH = "s2s-happypath"
# Dental appointment booking, its own domain and its own 50 cases. Separate from
# happy-path on purpose: pooling two populations under one dataset id would break
# the one-dataset-id = one-condition = one-population anchor the metrics rest on.
FAMILY_DENTAL = "s2s-dental"
FAMILY_LLM_DENTAL = "llm-dental"
# The instruction-following scenarios, run daily by every S2S agent in the default
# workspace, once per caller persona: the clean baseline plus four difficulty
# tiers. Each tier is its own dataset so noise never pools into the clean numbers
# and the board can plot adherence across tiers. A scenario is one slug; its
# family and every dataset id derive from it, so adding a domain is one entry
# here plus its Coval ids in ``Settings.coval_s2s_scenarios``.
_DOMAIN_SLUGS: tuple[str, ...] = ("bank", "happy-customer", "happy-smile")
# Extra test sets over a domain's agents, each graded only by its own judge. Slugs
# must not start with a domain name, or the web's prefix filter would pool them.
ADHERENCE_SLUGS: dict[str, Metric] = {
    "instruction-bank": Metric.INSTRUCTION_FOLLOWING,
    "workflow-bank": Metric.WORKFLOW_ADHERENCE,
}
# Migration 20261107_0049's ``benchmarks_v2.pooled_dataset_id`` keeps its own copy of
# these slugs, tiers and rooms; adding one needs a migration that recreates it.
SCENARIO_SLUGS: tuple[str, ...] = (*_DOMAIN_SLUGS, *ADHERENCE_SLUGS)
TIERS: tuple[Condition, ...] = (
    Condition.LOW,
    Condition.MEDIUM,
    Condition.HARD,
    Condition.EXTRA_HARD,
)
# The voice orchestration platforms' scenarios. They have no clean caller: each room
# the caller rings from is its own condition, quiet-room the baseline.
PLATFORM_SLUGS: tuple[str, ...] = ("id-roulette",)
HARNESS_SLUGS: dict[str, Metric] = {
    "interruption-yield": Metric.INTERRUPTION_YIELDED,
    "interruption-backchannel": Metric.BACKCHANNEL_CONTINUED,
}
ROOMS: tuple[Condition, ...] = (
    Condition.QUIET_ROOM,
    Condition.OFFICE_DESK,
    Condition.LANDLINE_WITH_AIR_CONDITIONER,
)


def scenario_family(slug: str) -> str:
    """The dataset family for the S2S scenario *slug*."""
    return f"s2s-{slug}"


def scenario_dataset_id(slug: str, condition: Condition) -> str | None:
    """Where *slug*'s runs under *condition* land; None for conditions it never runs."""
    if condition is Condition.CLEAN:
        return f"{scenario_family(slug)}-v1"
    if condition in TIERS:
        return f"{scenario_family(slug)}-{condition.value.replace('_', '-')}-v1"
    return None


def room_dataset_id(slug: str, room: Condition) -> str:
    """Where the platform scenario *slug*'s runs from *room* land."""
    return f"{scenario_family(slug)}-{room.value}-v1"


FAMILY_BANK = scenario_family("bank")
FAMILY_LLM_BANK = "llm-bank"

# Single-turn SLURP manifest (legacy, latency only) and the multi-turn Coval test
# set, split by caller condition so background noise never pools into the clean
# numbers.
DATASET_ID = "s2s-v1"
DATASET_ID_MULTITURN = "s2s-multiturn-v1"
DATASET_ID_MULTITURN_NOISY = "s2s-multiturn-noisy-v1"

DATASET_ID_HAPPYPATH = "s2s-happypath-v1"
DATASET_ID_HAPPYPATH_NOISY = "s2s-happypath-noisy-v1"
DATASET_ID_HAPPYPATH_ACCENTED = "s2s-happypath-accented-v1"

DATASET_ID_DENTAL = "s2s-dental-v1"
DATASET_ID_DENTAL_NOISY = "s2s-dental-noisy-v1"
DATASET_ID_DENTAL_ACCENTED = "s2s-dental-accented-v1"

# The same Coval dental test set driven over text: a separate population, never
# pooled with the voice rows.
DATASET_ID_LLM_DENTAL = "llm-dental-v1"

# The bank ids spelled out: the headline board and the text board key on them.
DATASET_ID_BANK = "s2s-bank-v1"
DATASET_ID_BANK_LOW = "s2s-bank-low-v1"
DATASET_ID_BANK_MEDIUM = "s2s-bank-medium-v1"
DATASET_ID_BANK_HARD = "s2s-bank-hard-v1"
DATASET_ID_BANK_EXTRA_HARD = "s2s-bank-extra-hard-v1"
DATASET_ID_LLM_BANK = "llm-bank-v1"

# Unlisted pairs are a configuration error, not a silent skip.
DATASET_IDS: dict[tuple[str, Condition], str | None] = {
    (FAMILY_MULTITURN, Condition.CLEAN): DATASET_ID_MULTITURN,
    (FAMILY_MULTITURN, Condition.NOISY): DATASET_ID_MULTITURN_NOISY,
    (FAMILY_HAPPYPATH, Condition.CLEAN): DATASET_ID_HAPPYPATH,
    (FAMILY_HAPPYPATH, Condition.NOISY): DATASET_ID_HAPPYPATH_NOISY,
    (FAMILY_HAPPYPATH, Condition.ACCENTED): DATASET_ID_HAPPYPATH_ACCENTED,
    (FAMILY_DENTAL, Condition.CLEAN): DATASET_ID_DENTAL,
    (FAMILY_DENTAL, Condition.NOISY): DATASET_ID_DENTAL_NOISY,
    (FAMILY_DENTAL, Condition.ACCENTED): DATASET_ID_DENTAL_ACCENTED,
    (FAMILY_LLM_DENTAL, Condition.CLEAN): DATASET_ID_LLM_DENTAL,
    (FAMILY_LLM_DENTAL, Condition.NOISY): None,
    (FAMILY_LLM_DENTAL, Condition.ACCENTED): None,
    (FAMILY_LLM_BANK, Condition.CLEAN): DATASET_ID_LLM_BANK,
    (FAMILY_LLM_BANK, Condition.NOISY): None,
    (FAMILY_LLM_BANK, Condition.ACCENTED): None,
    **{
        (scenario_family(slug), condition): scenario_dataset_id(slug, condition)
        for slug in SCENARIO_SLUGS
        for condition in Condition
        if condition is not Condition.SKIP
    },
    **{
        (scenario_family(slug), condition): (
            room_dataset_id(slug, condition) if condition in ROOMS else None
        )
        for slug in PLATFORM_SLUGS
        for condition in Condition
        if condition is not Condition.SKIP
    },
    **{
        (scenario_family(slug), condition): (
            scenario_dataset_id(slug, condition) if condition is Condition.CLEAN else None
        )
        for slug in HARNESS_SLUGS
        for condition in Condition
        if condition is not Condition.SKIP
    },
}


def dataset_id_for(family: str, condition: Condition) -> str | None:
    """The dataset id for *condition* within *family*, or None when not ingested."""
    if condition is Condition.SKIP:
        return None
    try:
        return DATASET_IDS[(family, condition)]
    except KeyError:
        raise ValueError(f"no dataset id for family {family!r} condition {condition!r}") from None


class DatasetMetrics(BaseModel, frozen=True):
    """One condition's metric contract.

    ``required`` is a single metric because it doubles as the population anchor:
    every optional metric's conversation ids must match it to be written.
    """

    benchmark: Benchmark = Benchmark.S2S
    required: Metric
    optional: frozenset[Metric] = frozenset()
    local: frozenset[Metric] = frozenset()
    optional_only_where_anchor_positive: bool = False

    @property
    def fetched(self) -> frozenset[Metric]:
        """Every metric worth asking Coval for; the rest are excluded."""
        return self.optional | {self.required}


def _ingested_id(slug: str, condition: Condition) -> str:
    """*slug*'s dataset id for a condition every scenario runs."""
    dataset_id = scenario_dataset_id(slug, condition)
    if dataset_id is None:
        raise ValueError(f"scenario {slug!r} never runs {condition!r}")
    return dataset_id


def pooled_dataset_id(slug: str, version: int = 1) -> str:
    """Every condition of *slug*'s test-set *version* read as one dataset.

    Never written by the fetch: the database function ``benchmarks_v2.pooled_dataset_id``
    pools the window views and rollups under this id.
    """
    return f"{scenario_family(slug)}-all-conditions-v{version}"


# Background noise sits in the lane Silero VAD uses for turn boundaries, so V2V
# is omitted for the noisy caller: not measured, not written, not warned about.
CONDITIONS: dict[str, DatasetMetrics] = {
    DATASET_ID_MULTITURN: DatasetMetrics(
        required=Metric.V2V,
        optional=frozenset({Metric.INSTRUCTION_FOLLOWING, Metric.INTERRUPTION_RATE}),
    ),
    DATASET_ID_MULTITURN_NOISY: DatasetMetrics(
        required=Metric.INSTRUCTION_FOLLOWING,
        optional=frozenset({Metric.INTERRUPTION_RATE}),
    ),
    DATASET_ID_HAPPYPATH: DatasetMetrics(
        required=Metric.V2V,
        optional=frozenset({Metric.INSTRUCTION_FOLLOWING, Metric.INTERRUPTION_RATE}),
    ),
    DATASET_ID_HAPPYPATH_NOISY: DatasetMetrics(
        required=Metric.INSTRUCTION_FOLLOWING,
        optional=frozenset({Metric.INTERRUPTION_RATE}),
    ),
    # These runs were scored without V2V attached, so anchoring on it would skip
    # every one with ``required_metric_absent``. Move the anchor back if they are
    # ever re-scored with it.
    DATASET_ID_HAPPYPATH_ACCENTED: DatasetMetrics(
        required=Metric.INSTRUCTION_FOLLOWING,
        optional=frozenset({Metric.INTERRUPTION_RATE}),
    ),
    DATASET_ID_DENTAL: DatasetMetrics(
        required=Metric.V2V,
        optional=frozenset({Metric.INSTRUCTION_FOLLOWING, Metric.INTERRUPTION_RATE}),
    ),
    DATASET_ID_DENTAL_NOISY: DatasetMetrics(
        required=Metric.INSTRUCTION_FOLLOWING,
        optional=frozenset({Metric.INTERRUPTION_RATE}),
    ),
    # Anchored like its happy-path sibling: the same accented persona's runs are
    # scored without V2V there, and anchoring on a metric the runs lack would
    # skip every one of them and leave the condition silently empty.
    DATASET_ID_DENTAL_ACCENTED: DatasetMetrics(
        required=Metric.INSTRUCTION_FOLLOWING,
        optional=frozenset({Metric.INTERRUPTION_RATE}),
    ),
    DATASET_ID_LLM_DENTAL: DatasetMetrics(
        benchmark=Benchmark.LLM,
        required=Metric.INSTRUCTION_FOLLOWING,
        local=frozenset({Metric.TTFT}),
    ),
    # The instruction-following scenarios, the daily public board. Latency is the
    # anchor on the clean caller because Coval's built-in metric is on every run;
    # "instruction following" is the Validate Expected Behaviors judge, a fraction
    # of the case's expected behaviors met, stored as a percentage under the same
    # metric the binary judges feed so the adherence chart needs no second series.
    # The tiers anchor on the judge instead: their noise sits in the lane VAD uses
    # for turn boundaries, so latency is neither measured nor asked for.
    **{
        _ingested_id(slug, Condition.CLEAN): DatasetMetrics(
            required=Metric.V2V,
            optional=frozenset(
                {Metric.INSTRUCTION_FOLLOWING, Metric.INTERRUPTION_RATE, Metric.CALL_LENGTH}
            ),
        )
        for slug in _DOMAIN_SLUGS
    },
    **{
        _ingested_id(slug, tier): DatasetMetrics(
            required=Metric.INSTRUCTION_FOLLOWING,
            optional=frozenset({Metric.INTERRUPTION_RATE, Metric.CALL_LENGTH}),
        )
        for slug in _DOMAIN_SLUGS
        for tier in TIERS
    },
    # Workflow runs replace the instruction tiers on the board, so they also carry
    # latency, interruption rate and call length for every caller, the noisy tiers
    # included. Call length anchors them, not the judge: every connected call has
    # one, so a run the judge missed keeps its other metrics and the judge can be
    # switched off.
    **{
        _ingested_id(slug, condition): (
            DatasetMetrics(
                required=Metric.CALL_LENGTH,
                optional=frozenset({metric, Metric.V2V, Metric.INTERRUPTION_RATE}),
            )
            if metric is Metric.WORKFLOW_ADHERENCE
            else DatasetMetrics(required=metric)
        )
        for slug, metric in ADHERENCE_SLUGS.items()
        for condition in (Condition.CLEAN, *TIERS)
    },
    # The platforms have no judge, so call length anchors every room: every call
    # that connected has one, while latency is missing on some calls and anchoring
    # on it dropped their CER and tool calls.
    **{
        room_dataset_id(slug, room): DatasetMetrics(
            required=Metric.CALL_LENGTH,
            optional=frozenset(
                {
                    Metric.V2V,
                    Metric.INTERRUPTION_RATE,
                    Metric.CHARACTER_ERROR_RATE,
                    Metric.TOOL_CALL_COUNT,
                }
            ),
        )
        for slug in PLATFORM_SLUGS
        for room in ROOMS
    },
    DATASET_ID_LLM_BANK: DatasetMetrics(
        benchmark=Benchmark.LLM,
        required=Metric.INSTRUCTION_FOLLOWING,
        local=frozenset({Metric.TTFT}),
    ),
    **{
        _ingested_id(slug, Condition.CLEAN): DatasetMetrics(
            required=Metric.INTERRUPTION_CUE_LANDED,
            optional=frozenset({judge}),
            optional_only_where_anchor_positive=True,
        )
        for slug, judge in HARNESS_SLUGS.items()
    },
}

# Pre-scoping behaviour, for any dataset without an entry above.
DEFAULT_CONDITION = DatasetMetrics(
    required=Metric.V2V,
    optional=frozenset({Metric.INSTRUCTION_FOLLOWING}),
)


def condition_for(dataset_id: str) -> DatasetMetrics:
    """The metric contract for *dataset_id*."""
    return CONDITIONS.get(dataset_id, DEFAULT_CONDITION)
