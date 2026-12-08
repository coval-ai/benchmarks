# Copyright 2026 The Coval Benchmarks Authors
# SPDX-License-Identifier: Apache-2.0

"""Whether one S2S model can start on one test set, and the arguments Corral gets."""

from __future__ import annotations

from collections.abc import Collection, Sequence
from dataclasses import dataclass

from coval_bench.db.registry_store import ModelRecord
from coval_bench.registries.metrics import active_metrics
from coval_bench.registries.models import Architecture, Orchestration
from coval_bench.s2s.conditions import CONDITIONS, Condition, scenario_dataset_id
from coval_bench.s2s.corral_start import corral_args
from coval_bench.s2s.run_plan import JUDGE, RunPlan
from coval_bench.s2s.scenario_map import metric_codes


class CannotStart(Exception):
    """Why this run cannot start; the message is safe to show an admin."""


@dataclass(frozen=True)
class RunStart:
    """One run ready to start: the name Corral runs the model under, and its arguments."""

    model: str
    test_set: str
    personas: tuple[str, ...]
    metrics: tuple[str, ...]
    args: tuple[str, ...]


def check_model(record: ModelRecord) -> None:
    """Refuse a model Corral does not run natively."""
    if (
        record.architecture is not Architecture.SPEECH_TO_SPEECH
        or record.orchestration is Orchestration.PLATFORM
    ):
        raise CannotStart("only a speech-to-speech model on the harness can be started")


def _known(noun: str, asked: Sequence[str] | None, listed: Sequence[str], test_set: str) -> None:
    if asked is not None and len(set(asked)) != len(asked):
        raise CannotStart(f"a {noun} is named more than once")
    missing = [name for name in asked or () if name not in listed]
    if missing:
        have = ", ".join(listed) or "none"
        raise CannotStart(f"{test_set} has no {noun} {', '.join(missing)}; it has {have}")


def _corral_model(plan: RunPlan, provider: str, model: str) -> tuple[str, str | None]:
    """The name Corral runs the model under, and whose prompt it borrows when it has none."""
    own = plan.agent_for(provider, model)
    if own is not None:
        return own, None
    name = f"{provider}/{model}"
    if name in plan.agents:
        raise CannotStart(f"{name} is another model's agent on {plan.test_set}")
    if plan.has_prompt_file:
        return name, None
    if plan.prompt_holder is None:
        raise CannotStart(f"{name} has no agent on {plan.test_set} to take its prompt from")
    return name, plan.prompt_holder


def _switched_off(plan: RunPlan, collected: Collection[str]) -> list[str]:
    """The metrics ``plan`` lists that are off; one we don't store has no switch."""
    codes = metric_codes(plan.test_set)
    on = active_metrics(collected)
    off = [name for name in plan.metrics if name in codes and codes[name].value not in on]
    stored = CONDITIONS.get(
        scenario_dataset_id(plan.test_set.rpartition(".")[0], Condition.CLEAN) or ""
    )
    needed = [name for name in off if stored is not None and codes[name] is stored.required]
    if needed:
        raise CannotStart(
            f"{plan.test_set} runs are only stored with {', '.join(needed)}, which is switched off"
        )
    return off


def run_start(
    record: ModelRecord,
    plan: RunPlan,
    *,
    personas: Sequence[str] | None = None,
    metrics: Sequence[str] | None = None,
    collected: Collection[str] | None = None,
) -> RunStart:
    """The run of ``record`` on ``plan``'s test set; a list left out means all it lists.

    ``collected`` is the codes of the metrics that are on: one that is off is left out,
    and refused when named. None scores whatever is asked.
    """
    check_model(record)
    _known("persona", personas, plan.personas, plan.test_set)
    _known("metric", metrics, plan.metrics, plan.test_set)
    off = _switched_off(plan, collected) if collected is not None else []
    if metrics is not None:
        named = [name for name in metrics if name in off]
        if named:
            raise CannotStart(f"{', '.join(named)} is switched off")
    elif off:
        metrics = [name for name in plan.metrics if name not in off]
        if not metrics:
            raise CannotStart(f"every metric {plan.test_set} lists is switched off")
    if metrics is not None and JUDGE in plan.metrics and JUDGE not in metrics:
        raise CannotStart(f"{plan.test_set} runs are only stored with its {JUDGE} metric")
    model, prompt_from = _corral_model(plan, record.provider, record.model)
    args = corral_args(
        model=model,
        test_set=plan.test_set,
        personas=personas,
        metrics=metrics,
        prompt_from=prompt_from,
    )
    return RunStart(
        model=model,
        test_set=plan.test_set,
        personas=tuple(personas or plan.personas),
        metrics=tuple(metrics or plan.metrics),
        args=tuple(args),
    )
