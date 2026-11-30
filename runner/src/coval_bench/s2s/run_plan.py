# Copyright 2026 The Coval Benchmarks Authors
# SPDX-License-Identifier: Apache-2.0

"""What a run on one test set can name, read from the scenario map."""

from __future__ import annotations

from dataclasses import dataclass

from pydantic import BaseModel, ValidationError

JUDGE = "judge"


class _Agent(BaseModel, frozen=True):
    registry_model: str
    provider: str | None = None


class _TestSet(BaseModel, frozen=True):
    agents: dict[str, _Agent] = {}
    personas: dict[str, object] = {}
    metric_ids: dict[str, object] = {}
    test_case_ids: dict[str, object] = {}
    system_prompt_uri: str | None = None
    tools_uri: str | None = None


@dataclass(frozen=True)
class RunPlan:
    """One test set's agents (by the name Corral runs them under), personas, metrics and cases."""

    test_set: str
    agents: dict[str, tuple[str | None, str]]
    personas: tuple[str, ...]
    metrics: tuple[str, ...]
    test_cases: tuple[str, ...]
    has_prompt_file: bool

    @property
    def prompt_holder(self) -> str | None:
        """The test set's only agent, whose prompt every model on it borrows; None with several."""
        return next(iter(self.agents)) if len(self.agents) == 1 else None

    def agent_for(self, provider: str, model: str) -> str | None:
        """The name of this registry model's own agent on the test set, if it has one."""
        for name, (agent_provider, registry_model) in self.agents.items():
            if (agent_provider, registry_model) == (provider, model):
                return name
        return None


def run_plan(raw: object, test_set: str) -> RunPlan | None:
    """The plan for ``test_set`` (``name.version``), or None when the map has no such entry."""
    name, _, version = test_set.rpartition(".")
    versions = raw.get(name) if isinstance(raw, dict) and name else None
    entry = versions.get(version) if isinstance(versions, dict) else None
    if not isinstance(entry, dict):
        return None
    try:
        parsed = _TestSet.model_validate(entry)
    except ValidationError as exc:
        raise ValueError(f"scenario map entry {test_set} is malformed") from exc
    return RunPlan(
        test_set=test_set,
        agents={
            key: (agent.provider, agent.registry_model) for key, agent in parsed.agents.items()
        },
        personas=tuple(parsed.personas),
        metrics=tuple(parsed.metric_ids),
        test_cases=tuple(parsed.test_case_ids),
        has_prompt_file=bool(parsed.system_prompt_uri and parsed.tools_uri),
    )
