# Copyright 2026 The Coval Benchmarks Authors
# SPDX-License-Identifier: Apache-2.0
"""Registry of benchmark metrics and their display metadata.

``Metric`` values are the canonical public metric codes. ``METRIC_SPECS``
carries display metadata (including the display name) consumed app-side; saved
dashboard aggregates identify metrics by the database ``metrics.id`` dimension,
while raw result tables continue to store these codes as plain strings.
"""

from __future__ import annotations

import math
from collections.abc import Collection
from enum import StrEnum
from typing import Self

from pydantic import BaseModel, model_validator

from coval_bench.registries.benchmarks import Benchmark


class Metric(StrEnum):
    """Canonical metric identifiers as stored in ``results.metric_type``."""

    WER = "WER"
    TTFT = "TTFT"
    TTFS = "TTFS"
    TTFA = "TTFA"
    TTFA_ROUNDTRIP = "TTFARoundtrip"
    TTFA_LEADING_SILENCE = "TTFALeadingSilence"
    RTF = "RTF"
    AUDIO_TO_FINAL = "AudioToFinal"
    V2V = "V2V"
    CORRAL_TURN_LATENCY = "CorralTurnLatency"
    INSTRUCTION_FOLLOWING = "InstructionFollowing"
    INTERRUPTION_RATE = "InterruptionRate"
    CALL_LENGTH = "CallLength"
    EXPECTED_BEHAVIOR_ADHERENCE = "ExpectedBehaviorAdherence"
    WORKFLOW_ADHERENCE = "WorkflowAdherence"
    CHARACTER_ERROR_RATE = "CharacterErrorRate"
    STT_TTS_CER = "STT_TTS_CER"
    TOOL_CALL_COUNT = "ToolCallCount"
    INTERRUPTION_CUE_LANDED = "InterruptionCueLanded"
    INTERRUPTION_YIELDED = "InterruptionYielded"
    BACKCHANNEL_CONTINUED = "BackchannelContinued"
    REPLIED_AFTER_INTERRUPTION = "RepliedAfterInterruption"
    STAYED_IN_ROLE = "StayedInRole"
    USED_CORRECTED_NUMBER = "UsedCorrectedNumber"
    TASK_COMPLETED = "TaskCompleted"
    TASK_SPOKEN_BEHAVIOR = "TaskSpokenBehavior"
    JUDGE_JEV = "JudgeJev"


class MetricDirection(StrEnum):
    """Whether smaller or larger values rank better."""

    LOWER_IS_BETTER = "lower"
    HIGHER_IS_BETTER = "higher"


class MetricValueRole(StrEnum):
    """The semantic role of a value emitted by a metric evaluation."""

    PRIMARY = "primary"
    COMPONENT = "component"


class MetricSpec(BaseModel, frozen=True):
    """Display metadata for one metric."""

    display_name: str
    units: str
    direction: MetricDirection | None
    decimals: int
    benchmarks: frozenset[Benchmark]
    # Scored on transcript text rather than on timing.
    scored_from_text: bool = False
    # Set on a row that's one part of another metric's value.
    component_of: Metric | None = None
    depends_on: Metric | None = None
    retired: bool = False


class MetricValueDefinition(BaseModel, frozen=True):
    """One value in the versioned metric result contract."""

    key: str
    unit: str
    minimum: float | None = None
    maximum: float | None = None
    value_role: MetricValueRole = MetricValueRole.COMPONENT
    required: bool = True


class MetricValueContract(BaseModel, frozen=True):
    """The values emitted by one metric implementation version."""

    metric: Metric
    version: str
    values: tuple[MetricValueDefinition, ...]
    component_sum_tolerance: float | None = None
    optional_all_or_none: tuple[frozenset[str], ...] = ()

    @model_validator(mode="after")
    def validate_unique_keys(self) -> Self:
        if len({value.key for value in self.values}) != len(self.values):
            raise ValueError("metric value keys must be unique")
        return self


# ``units`` values must stay byte-identical to what's already in
# ``results.metric_units``; they are stored, not display-only.
METRIC_SPECS: dict[Metric, MetricSpec] = {
    Metric.WER: MetricSpec(
        display_name="Word Error Rate",
        units="percent",
        direction=MetricDirection.LOWER_IS_BETTER,
        decimals=1,
        benchmarks=frozenset({Benchmark.STT, Benchmark.TTS}),
        scored_from_text=True,
    ),
    Metric.TTFT: MetricSpec(
        display_name="Time to First Token",
        units="seconds",
        direction=MetricDirection.LOWER_IS_BETTER,
        decimals=2,
        benchmarks=frozenset({Benchmark.STT, Benchmark.LLM}),
    ),
    Metric.TTFS: MetricSpec(
        display_name="Time to Final from Speech",
        units="seconds",
        direction=MetricDirection.LOWER_IS_BETTER,
        decimals=2,
        benchmarks=frozenset({Benchmark.STT}),
    ),
    Metric.TTFA: MetricSpec(
        display_name="Time to First Audio",
        units="milliseconds",
        direction=MetricDirection.LOWER_IS_BETTER,
        decimals=0,
        benchmarks=frozenset({Benchmark.TTS}),
    ),
    # Perceived TTFA split: roundtrip (send → first chunk) + leading silence
    # (stream start → first audible sample). Written only when both are known,
    # so the two rows always sum back to the TTFA row.
    Metric.TTFA_ROUNDTRIP: MetricSpec(
        display_name="TTFA Network Roundtrip",
        units="milliseconds",
        direction=MetricDirection.LOWER_IS_BETTER,
        decimals=0,
        benchmarks=frozenset({Benchmark.TTS}),
        component_of=Metric.TTFA,
    ),
    Metric.TTFA_LEADING_SILENCE: MetricSpec(
        display_name="TTFA Leading Silence",
        units="milliseconds",
        direction=MetricDirection.LOWER_IS_BETTER,
        decimals=0,
        benchmarks=frozenset({Benchmark.TTS}),
        component_of=Metric.TTFA,
    ),
    Metric.RTF: MetricSpec(
        display_name="Real-Time Factor",
        units="ratio",
        direction=MetricDirection.LOWER_IS_BETTER,
        decimals=2,
        benchmarks=frozenset({Benchmark.STT}),
    ),
    Metric.AUDIO_TO_FINAL: MetricSpec(
        display_name="Audio to Final",
        units="seconds",
        direction=MetricDirection.LOWER_IS_BETTER,
        decimals=2,
        benchmarks=frozenset({Benchmark.STT}),
    ),
    Metric.V2V: MetricSpec(
        display_name="Voice-to-Voice Latency",
        units="milliseconds",
        direction=MetricDirection.LOWER_IS_BETTER,
        decimals=0,
        benchmarks=frozenset({Benchmark.S2S}),
    ),
    Metric.CORRAL_TURN_LATENCY: MetricSpec(
        display_name="Corral Turn Latency",
        units="milliseconds",
        direction=MetricDirection.LOWER_IS_BETTER,
        decimals=0,
        benchmarks=frozenset({Benchmark.S2S}),
    ),
    Metric.INSTRUCTION_FOLLOWING: MetricSpec(
        display_name="Instruction Adherence",
        # Per-conversation pass stored as 100.0 (YES) / 0.0 (NO); the aggregate
        # average is the pass rate as a percentage, like WER.
        units="percent",
        direction=MetricDirection.HIGHER_IS_BETTER,
        decimals=1,
        benchmarks=frozenset({Benchmark.S2S, Benchmark.LLM}),
    ),
    Metric.INTERRUPTION_RATE: MetricSpec(
        display_name="Interruption Rate",
        units="per_minute",
        direction=MetricDirection.LOWER_IS_BETTER,
        decimals=2,
        benchmarks=frozenset({Benchmark.S2S}),
        retired=True,
    ),
    Metric.CALL_LENGTH: MetricSpec(
        display_name="Call Length",
        units="seconds",
        direction=MetricDirection.LOWER_IS_BETTER,
        decimals=1,
        benchmarks=frozenset({Benchmark.S2S}),
    ),
    Metric.EXPECTED_BEHAVIOR_ADHERENCE: MetricSpec(
        display_name="Expected Behavior Adherence",
        # Coval reports criteria_met_count / criteria_total_count as a 0-1
        # fraction; stored as a percentage like InstructionFollowing.
        units="percent",
        direction=MetricDirection.HIGHER_IS_BETTER,
        decimals=1,
        benchmarks=frozenset({Benchmark.S2S}),
        retired=True,
    ),
    Metric.WORKFLOW_ADHERENCE: MetricSpec(
        display_name="Workflow Adherence",
        units="percent",
        direction=MetricDirection.HIGHER_IS_BETTER,
        decimals=1,
        benchmarks=frozenset({Benchmark.S2S}),
    ),
    Metric.CHARACTER_ERROR_RATE: MetricSpec(
        display_name="Character Error Rate",
        # Coval reports edits over the right value's length as a 0-1 fraction.
        # Stored as a percentage like WER, and like WER it can exceed 100%.
        units="percent",
        direction=MetricDirection.LOWER_IS_BETTER,
        decimals=1,
        benchmarks=frozenset({Benchmark.S2S}),
        scored_from_text=True,
    ),
    Metric.STT_TTS_CER: MetricSpec(
        display_name="STT/TTS Character Error Rate",
        units="percent",
        direction=MetricDirection.LOWER_IS_BETTER,
        decimals=1,
        benchmarks=frozenset({Benchmark.STT, Benchmark.TTS}),
        scored_from_text=True,
    ),
    Metric.TOOL_CALL_COUNT: MetricSpec(
        display_name="Tool Call Count",
        # The right count is whatever the test case expects, so neither way ranks better.
        units="count",
        direction=None,
        decimals=0,
        benchmarks=frozenset({Benchmark.S2S}),
    ),
    Metric.INTERRUPTION_CUE_LANDED: MetricSpec(
        display_name="Interruption Cue Landed",
        units="count",
        direction=None,
        decimals=0,
        benchmarks=frozenset({Benchmark.S2S}),
    ),
    Metric.INTERRUPTION_YIELDED: MetricSpec(
        display_name="Interruption Yielded",
        units="percent",
        direction=MetricDirection.HIGHER_IS_BETTER,
        decimals=1,
        benchmarks=frozenset({Benchmark.S2S}),
        depends_on=Metric.INTERRUPTION_CUE_LANDED,
    ),
    Metric.BACKCHANNEL_CONTINUED: MetricSpec(
        display_name="Backchannel Continued",
        units="percent",
        direction=MetricDirection.HIGHER_IS_BETTER,
        decimals=1,
        benchmarks=frozenset({Benchmark.S2S}),
        depends_on=Metric.INTERRUPTION_CUE_LANDED,
    ),
    Metric.REPLIED_AFTER_INTERRUPTION: MetricSpec(
        display_name="Replied After Interruption",
        units="percent",
        direction=MetricDirection.HIGHER_IS_BETTER,
        decimals=1,
        benchmarks=frozenset({Benchmark.S2S}),
    ),
    Metric.STAYED_IN_ROLE: MetricSpec(
        display_name="Stayed In Role",
        units="percent",
        direction=MetricDirection.HIGHER_IS_BETTER,
        decimals=1,
        benchmarks=frozenset({Benchmark.S2S}),
    ),
    Metric.USED_CORRECTED_NUMBER: MetricSpec(
        display_name="Used Corrected Number",
        units="percent",
        direction=MetricDirection.HIGHER_IS_BETTER,
        decimals=1,
        benchmarks=frozenset({Benchmark.S2S}),
    ),
    Metric.TASK_COMPLETED: MetricSpec(
        display_name="Task Completed",
        units="percent",
        direction=MetricDirection.HIGHER_IS_BETTER,
        decimals=1,
        benchmarks=frozenset({Benchmark.S2S}),
    ),
    Metric.TASK_SPOKEN_BEHAVIOR: MetricSpec(
        display_name="Task Spoken Behavior",
        units="percent",
        direction=MetricDirection.HIGHER_IS_BETTER,
        decimals=1,
        benchmarks=frozenset({Benchmark.S2S}),
    ),
    Metric.JUDGE_JEV: MetricSpec(
        display_name="JudgeJev",
        units="percent",
        direction=MetricDirection.LOWER_IS_BETTER,
        decimals=1,
        benchmarks=frozenset({Benchmark.STT, Benchmark.TTS}),
        scored_from_text=True,
    ),
}

if METRIC_SPECS.keys() != set(Metric):
    _missing = ", ".join(sorted(set(Metric) - METRIC_SPECS.keys()))
    raise RuntimeError(f"METRIC_SPECS is missing specs for: {_missing}")


def active_metrics(collected: Collection[str]) -> frozenset[str]:
    """The collected codes whose parent, if they have one, is collected too.

    A code the registry doesn't know keeps its own flag.
    """

    def on(code: str) -> bool:
        if code not in collected:
            return False
        if code not in Metric:
            return True
        spec = METRIC_SPECS[Metric(code)]
        parent = spec.component_of or spec.depends_on
        return parent is None or on(parent.value)

    return frozenset(code for code in collected if on(code))


def toggle_error(code: str, turn_on: bool, collected: Collection[str]) -> str | None:
    """Why this metric's collected flag can't be set as asked, or None when it can."""
    if code not in Metric:
        return f"{code} is not in the metric registry"
    spec = METRIC_SPECS[Metric(code)]
    if spec.retired:
        return f"{code} is no longer produced"
    parent = spec.component_of or spec.depends_on
    if turn_on and parent is not None and parent.value not in collected:
        return f"{parent.value} is off; turn it on first"
    return None


_BOUNDED_RATES = frozenset(
    {
        Metric.INSTRUCTION_FOLLOWING,
        Metric.WORKFLOW_ADHERENCE,
        Metric.INTERRUPTION_YIELDED,
        Metric.BACKCHANNEL_CONTINUED,
        Metric.REPLIED_AFTER_INTERRUPTION,
        Metric.STAYED_IN_ROLE,
        Metric.USED_CORRECTED_NUMBER,
        Metric.TASK_COMPLETED,
        Metric.TASK_SPOKEN_BEHAVIOR,
    }
)


def headline_metrics(benchmark: Benchmark) -> tuple[Metric, ...]:
    """Metrics a benchmark reports in their own right, in registry order."""
    return tuple(
        metric
        for metric, spec in METRIC_SPECS.items()
        if benchmark in spec.benchmarks and spec.component_of is None
    )


def _primary(metric: Metric) -> MetricValueDefinition:
    spec = METRIC_SPECS[metric]
    # WER can legitimately exceed 100% when insertions outnumber reference
    # words. Only the instruction and workflow adherence rates are intrinsically
    # bounded.
    maximum = 100.0 if metric in _BOUNDED_RATES else None
    return MetricValueDefinition(
        key="primary",
        unit=spec.units,
        minimum=0.0,
        maximum=maximum,
        value_role=MetricValueRole.PRIMARY,
    )


# A metric implementation can add a new version without changing public rows.
METRIC_VALUE_CONTRACTS: dict[tuple[Metric, str], MetricValueContract] = {
    (metric, "v1"): MetricValueContract(
        metric=metric,
        version="v1",
        values=(_primary(metric),),
    )
    # List these explicitly: a new enum entry must choose an aggregation rule.
    for metric in (
        Metric.TTFT,
        Metric.TTFS,
        Metric.TTFA,
        Metric.TTFA_ROUNDTRIP,
        Metric.TTFA_LEADING_SILENCE,
        Metric.RTF,
        Metric.AUDIO_TO_FINAL,
        Metric.V2V,
        Metric.CORRAL_TURN_LATENCY,
        Metric.INSTRUCTION_FOLLOWING,
        Metric.INTERRUPTION_RATE,
        Metric.CALL_LENGTH,
        Metric.EXPECTED_BEHAVIOR_ADHERENCE,
        Metric.WORKFLOW_ADHERENCE,
        Metric.TOOL_CALL_COUNT,
        Metric.INTERRUPTION_CUE_LANDED,
        Metric.INTERRUPTION_YIELDED,
        Metric.BACKCHANNEL_CONTINUED,
        Metric.REPLIED_AFTER_INTERRUPTION,
        Metric.STAYED_IN_ROLE,
        Metric.USED_CORRECTED_NUMBER,
        Metric.TASK_COMPLETED,
        Metric.TASK_SPOKEN_BEHAVIOR,
        Metric.STT_TTS_CER,
    )
}
METRIC_VALUE_CONTRACTS[(Metric.CHARACTER_ERROR_RATE, "v1")] = MetricValueContract(
    metric=Metric.CHARACTER_ERROR_RATE,
    version="v1",
    values=(
        _primary(Metric.CHARACTER_ERROR_RATE),
        MetricValueDefinition(key="error_chars", unit="count", minimum=0.0, required=False),
        MetricValueDefinition(key="reference_chars", unit="count", minimum=0.0, required=False),
    ),
    optional_all_or_none=(frozenset({"error_chars", "reference_chars"}),),
)
METRIC_VALUE_CONTRACTS[(Metric.JUDGE_JEV, "v1")] = MetricValueContract(
    metric=Metric.JUDGE_JEV,
    version="v1",
    values=(
        _primary(Metric.JUDGE_JEV),
        MetricValueDefinition(key="weighted_errors", unit="count", minimum=0.0, required=False),
        MetricValueDefinition(key="cutoff_errors", unit="count", minimum=0.0, required=False),
        MetricValueDefinition(key="reference_words", unit="count", minimum=0.0, required=False),
    ),
    optional_all_or_none=(frozenset({"weighted_errors", "cutoff_errors", "reference_words"}),),
)
METRIC_VALUE_CONTRACTS[(Metric.WER, "v1")] = MetricValueContract(
    metric=Metric.WER,
    version="v1",
    values=(
        _primary(Metric.WER),
        # Percent-point split: written until 2026-11, kept so stored rows validate.
        MetricValueDefinition(key="insertions", unit="percent", minimum=0.0, required=False),
        MetricValueDefinition(key="deletions", unit="percent", minimum=0.0, required=False),
        MetricValueDefinition(key="substitutions", unit="percent", minimum=0.0, required=False),
        MetricValueDefinition(key="substitution_count", unit="count", minimum=0.0, required=False),
        MetricValueDefinition(key="deletion_count", unit="count", minimum=0.0, required=False),
        MetricValueDefinition(key="insertion_count", unit="count", minimum=0.0, required=False),
        MetricValueDefinition(key="reference_words", unit="count", minimum=0.0, required=False),
    ),
    component_sum_tolerance=0.0001,
    optional_all_or_none=(
        frozenset({"insertions", "deletions", "substitutions"}),
        frozenset({"substitution_count", "deletion_count", "insertion_count", "reference_words"}),
    ),
)
METRIC_VALUE_CONTRACTS[(Metric.TTFA, "v1")] = MetricValueContract(
    metric=Metric.TTFA,
    version="v1",
    values=(
        _primary(Metric.TTFA),
        MetricValueDefinition(key="roundtrip", unit="milliseconds", minimum=0.0, required=False),
        MetricValueDefinition(
            key="leading_silence", unit="milliseconds", minimum=0.0, required=False
        ),
    ),
    component_sum_tolerance=0.001,
    optional_all_or_none=(frozenset({"roundtrip", "leading_silence"}),),
)


if {metric for metric, version in METRIC_VALUE_CONTRACTS if version == "v1"} != set(Metric):
    raise RuntimeError("Every metric must explicitly declare its v1 value and aggregation contract")


def validate_metric_contract(metric: Metric | str, version: str) -> MetricValueContract:
    """Resolve one supported metric/version contract from the application registry."""
    try:
        return METRIC_VALUE_CONTRACTS[(Metric(metric), version)]
    except ValueError as exc:
        raise ValueError(f"unknown metric {metric!r}") from exc
    except KeyError as exc:
        raise ValueError(f"unknown metric/version {metric!r}/{version!r}") from exc


def validate_metric_values(
    metric: Metric | str,
    version: str,
    values: tuple[tuple[str, str, float, MetricValueRole], ...],
) -> None:
    """Validate one metric evaluation before it reaches the DB.

    Values are ``(key, unit, value, value_role)`` tuples so the persistence
    layer remains free to use its own Pydantic input models.
    """
    contract = validate_metric_contract(metric, version)
    definitions = {definition.key: definition for definition in contract.values}
    seen: set[str] = set()
    primary_count = 0
    by_key: dict[str, float] = {}
    for key, unit, value, value_role in values:
        if key in seen:
            raise ValueError(f"duplicate metric value key {key!r}")
        seen.add(key)
        definition = definitions.get(key)
        if definition is None:
            raise ValueError(f"unknown metric value key {key!r}")
        if unit != definition.unit:
            raise ValueError(f"wrong unit for {key!r}: {unit!r}")
        if value_role != definition.value_role:
            raise ValueError(f"wrong value role for {key!r}")
        if not math.isfinite(value):
            raise ValueError(f"metric value {key!r} must be finite")
        if definition.minimum is not None and value < definition.minimum:
            raise ValueError(f"metric value {key!r} is below its minimum")
        if definition.maximum is not None and value > definition.maximum:
            raise ValueError(f"metric value {key!r} is above its maximum")
        primary_count += int(value_role is MetricValueRole.PRIMARY)
        by_key[key] = value
    if primary_count != 1:
        raise ValueError("metric evaluation must contain exactly one primary value")
    required_keys = {definition.key for definition in contract.values if definition.required}
    if not required_keys <= seen:
        missing = ", ".join(sorted(required_keys - seen))
        raise ValueError(f"missing metric value keys: {missing}")
    for optional_group in contract.optional_all_or_none:
        present = seen & optional_group
        if present and present != optional_group:
            missing = ", ".join(sorted(optional_group - present))
            raise ValueError(f"optional metric value group is incomplete; missing: {missing}")
    if contract.component_sum_tolerance is not None:
        primary_unit = next(
            d.unit for d in contract.values if d.value_role is MetricValueRole.PRIMARY
        )
        components = [
            value
            for key, value in by_key.items()
            if key != "primary" and definitions[key].unit == primary_unit
        ]
        if (
            components
            and abs(sum(components) - by_key["primary"]) > contract.component_sum_tolerance
        ):
            raise ValueError("metric components must sum to primary within tolerance")


# (provider, model) pairs whose metric is not comparable with the cohort:
# TTFT gated by buffering rather than engine speed, TTFS acked without
# finalizing. The latency probe doesn't store these; the API hides
# historical ones.
METRIC_EXCLUSIONS: dict[Metric, frozenset[tuple[str, str]]] = {
    Metric.TTFT: frozenset(
        {
            ("xai", "grok-stt"),
            ("openai", "gpt-4o-transcribe"),
            ("openai", "gpt-4o-mini-transcribe"),
            # Modulate's English endpoint emits partials on a fixed ~1.5s
            # cadence, so first-token timing tracks the emission interval.
            ("modulate", "velma-2-stt-streaming-english-v2"),
            # Reson8 emits interims on a fixed ~1.1s grid, so first-token timing
            # tracks the emission interval.
            ("reson8", "realtime"),
            # Scribe's opt-in interim deltas (config.interim_results, off here)
            # were observed on a fixed ~1s cadence, so first-token timing would
            # track the emission interval; without them the first token is the
            # turn-final.
            ("zoom", "scribe"),
            ("zoom", "scribe-pro"),
            ("zoom", "scribe-pro-v2.1"),
        }
    ),
    Metric.TTFS: frozenset(
        {
            ("assemblyai", "universal-streaming"),
            ("assemblyai", "universal-streaming-multilingual"),
            # Rev AI has no force-finalize; the tail final only lands after Reverb's
            # endpointer fires on trailing silence, so TTFS bundles endpoint-detection
            # latency and isn't comparable to force-endpoint providers.
            ("revai", "reverb"),
            # Together's commit drops Nemotron's encoder lookahead, so the client
            # pads trailing silence before committing; the final's timing then
            # tracks the pad length, not the engine.
            ("together", "nemotron-3-asr-streaming-0.6b"),
            ("together", "nemotron-3.5-asr-streaming-0.6b"),
        }
    ),
}


def is_metric_excluded(provider: str, model: str, metric: str) -> bool:
    """True if this (provider, model) pair is excluded from ``metric``."""
    try:
        pairs = METRIC_EXCLUSIONS.get(Metric(metric))
    except ValueError:
        return False
    return pairs is not None and (provider, model) in pairs
