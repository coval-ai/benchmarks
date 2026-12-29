# Copyright 2026 The Coval Benchmarks Authors
# SPDX-License-Identifier: Apache-2.0

"""The S2S fetch's Coval ids, read from the scenario map each assets apply publishes.

Reading it when the fetch runs means a new agent needs only the assets apply, not a
re-plan of the prod job that used to copy these ids into its environment.
"""

from __future__ import annotations

from collections.abc import Collection
from typing import Annotated, Any

import structlog
from pydantic import BaseModel, StringConstraints

from coval_bench import gcs
from coval_bench.config import ScenarioCovalIds, Settings
from coval_bench.registries import Metric
from coval_bench.s2s.conditions import ADHERENCE_SLUGS, HARNESS_SLUGS, PLATFORM_SLUGS

logger = structlog.get_logger("coval_bench.s2s.scenario_map")

FETCHED_SCENARIOS: tuple[str, ...] = ("workflow-bank",)
_DAILY_SCENARIO = "workflow-bank"
_JUDGE_FIELDS = {"workflow-bank": "workflow_metric_id"}
_DAILY_METRICS = {
    "coval_s2s_latency_metric_id": "latency",
    "coval_s2s_interruption_metric_id": "interruption_rate",
    "coval_s2s_call_length_metric_id": "call_length",
}
_OPTIONAL_DAILY_METRICS = frozenset({"interruption_rate"})
_CLEAN_PERSONA_LABEL = "Clean Speech Baseline"
# Metrics the platform rows can carry; any other map key (e.g. one Coval adds before
# we store it) is left out rather than failing the fetch.
_PLATFORM_METRICS = {
    "latency": Metric.V2V,
    "interruption_rate": Metric.INTERRUPTION_RATE,
    "call_length": Metric.CALL_LENGTH,
    "character_error_rate": Metric.CHARACTER_ERROR_RATE,
    "tool_call_count": Metric.TOOL_CALL_COUNT,
}
_HARNESS_METRICS = {
    "gate": Metric.INTERRUPTION_CUE_LANDED,
    "yielded": Metric.INTERRUPTION_YIELDED,
    "continued": Metric.BACKCHANNEL_CONTINUED,
}
# Scores Coval reads from the traces Corral sends, so only a call Corral starts has them.
# The queued fetch stores them; the scheduled fetch never lists them. Corral's next goes here.
_CORRAL_METRICS = {
    "corral_turn_latency": Metric.CORRAL_TURN_LATENCY,
    "answered_again": Metric.REPLIED_AFTER_INTERRUPTION,
    "task_passed": Metric.TASK_COMPLETED,
}
_TASK_RESULT = "task_passed"
_CORRAL_JUDGES = {
    "stays-in-role": Metric.STAYED_IN_ROLE,
    "corrected-number": Metric.USED_CORRECTED_NUMBER,
}

# Coval ids go into run filters as agent_id="…", so quotes or spaces must never pass.
_CovalId = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9_-]+$")]


class _Ref(BaseModel, frozen=True):
    id: _CovalId


class _Agent(BaseModel, frozen=True):
    id: _CovalId
    registry_model: str
    provider: str | None = None
    variant_id: str | None = None


class _Schedule(BaseModel, frozen=True):
    enabled: bool


class _Schedules(BaseModel, frozen=True):
    schedules: dict[str, _Schedule]


class _ScenarioVersion(_Schedules, frozen=True):
    test_set_id: _CovalId
    agents: dict[str, _Agent]
    personas: dict[str, _Ref]
    judge: _Ref | None
    metric_ids: dict[str, _CovalId]
    run_template_ids: dict[str, _CovalId] = {}
    workspace_id: _CovalId | None = None


def _newest_live(versions: dict[str, Any]) -> _ScenarioVersion | None:
    """The newest version with an enabled schedule, or None when none is scheduled."""
    live = [
        (int(version.removeprefix("v")), assets)
        for version, assets in versions.items()
        if any(s.enabled for s in _Schedules.model_validate(assets).schedules.values())
    ]
    if not live:
        return None
    return _ScenarioVersion.model_validate(max(live, key=lambda pair: pair[0])[1])


def _live_version(name: str, versions: object) -> _ScenarioVersion:
    """The scenario's newest version with an enabled schedule."""
    if not isinstance(versions, dict):
        raise ValueError(f"scenario map has no {name!r} scenario")
    live = _newest_live(versions)
    if live is None:
        raise ValueError(f"scenario map has no {name!r} version with an enabled schedule")
    return live


def _scenario_ids(name: str, assets: _ScenarioVersion) -> ScenarioCovalIds:
    if not assets.agents:
        raise ValueError(f"scenario map {name!r} has no agents")
    if "clean" not in assets.personas:
        raise ValueError(f"scenario map {name!r} has no clean persona")
    agents: dict[str, str] = {}
    for agent in assets.agents.values():
        if agent.registry_model in agents:
            raise ValueError(f"scenario map {name!r} repeats model {agent.registry_model!r}")
        agents[agent.registry_model] = agent.id
    field = _JUDGE_FIELDS.get(name)
    if field and assets.judge is None:
        raise ValueError(f"scenario map {name!r} has no judge")
    judge = {field: assets.judge.id} if field and assets.judge else {}
    return ScenarioCovalIds.model_validate(
        {
            "test_set_id": assets.test_set_id,
            "agents": agents,
            "personas": {condition: persona.id for condition, persona in assets.personas.items()},
            **judge,
        }
    )


def _platform_ids(name: str, assets: _ScenarioVersion) -> ScenarioCovalIds:
    """A platform scenario's ids, its agents keyed "provider/model" like registry rows."""
    if not assets.agents:
        raise ValueError(f"scenario map {name!r} has no agents")
    if not assets.personas:
        raise ValueError(f"scenario map {name!r} has no personas")
    agents: dict[str, str] = {}
    variant_ids: dict[str, str] = {}
    for agent in assets.agents.values():
        if not agent.provider:
            raise ValueError(f"scenario map {name!r} has an agent without a provider")
        key = f"{agent.provider}/{agent.registry_model}"
        if key in agents:
            raise ValueError(f"scenario map {name!r} repeats agent {key!r}")
        agents[key] = agent.id
        if agent.variant_id:
            variant_ids[key] = agent.variant_id
    return ScenarioCovalIds(
        test_set_id=assets.test_set_id,
        agents=agents,
        personas={condition: persona.id for condition, persona in assets.personas.items()},
        variant_ids=variant_ids,
        metric_ids={
            metric.value: assets.metric_ids[key]
            for key, metric in _PLATFORM_METRICS.items()
            if assets.metric_ids.get(key)
        },
    )


def _harness_ids(name: str, versions: dict[str, Any]) -> ScenarioCovalIds:
    """A Corral suite's v1 ids, matching its v1 dataset. Corral starts these runs, so
    they have no schedule; its agents are found at fetch time, so none are listed here."""
    if "v1" not in versions:
        raise ValueError(f"scenario map {name!r} has no v1")
    newer = sorted(version for version in versions if version != "v1")
    if newer:
        logger.warning("harness_newer_version_unread", scenario=name, versions=newer)
    assets = _ScenarioVersion.model_validate(versions["v1"])
    if len(assets.personas) != 1:
        raise ValueError(f"scenario map {name!r} needs exactly one caller persona")
    if not assets.workspace_id:
        raise ValueError(f"scenario map {name!r} has no workspace id")
    metric_ids = {
        metric.value: assets.metric_ids[key]
        for key, metric in _HARNESS_METRICS.items()
        if assets.metric_ids.get(key)
    }
    needed = {Metric.INTERRUPTION_CUE_LANDED.value, HARNESS_SLUGS[name].value}
    if not needed <= metric_ids.keys():
        raise ValueError(
            f"scenario map {name!r} has no metric id for {sorted(needed - metric_ids.keys())}"
        )
    (persona,) = assets.personas.values()
    return ScenarioCovalIds(
        test_set_id=assets.test_set_id,
        personas={"clean": persona.id},
        metric_ids=metric_ids,
        workspace_id=assets.workspace_id,
    )


def scenario_map_fields(raw: object) -> dict[str, Any]:
    """The Settings fields the fetch reads, built from a parsed scenario map."""
    if not isinstance(raw, dict):
        raise ValueError("scenario map is not a JSON object")
    live = {name: _live_version(name, raw.get(name)) for name in FETCHED_SCENARIOS}
    scenarios = {name: _scenario_ids(name, assets) for name, assets in live.items()}
    for name in PLATFORM_SLUGS:
        versions = raw.get(name)
        try:
            assets = _newest_live(versions) if isinstance(versions, dict) else None
            if assets is None:
                logger.info("platform_scenario_not_scheduled", scenario=name)
                continue
            scenarios[name] = _platform_ids(name, assets)
        except ValueError as exc:
            logger.error("platform_scenario_invalid", scenario=name, error=str(exc))
    for name in HARNESS_SLUGS:
        versions = raw.get(name)
        if not isinstance(versions, dict):
            logger.info("harness_scenario_absent", scenario=name)
            continue
        try:
            scenarios[name] = _harness_ids(name, versions)
        except ValueError as exc:
            logger.error("harness_scenario_invalid", scenario=name, error=str(exc))
    daily = live[_DAILY_SCENARIO]
    missing = sorted(
        key
        for key in _DAILY_METRICS.values()
        if key not in _OPTIONAL_DAILY_METRICS and not daily.metric_ids.get(key)
    )
    if missing:
        raise ValueError(f"scenario map {_DAILY_SCENARIO!r} has no metric id for {missing}")
    for key in sorted(_OPTIONAL_DAILY_METRICS - daily.metric_ids.keys()):
        logger.info("daily_metric_not_configured", scenario=_DAILY_SCENARIO, metric=key)
    clean_persona_id = daily.personas["clean"].id
    return {
        "coval_s2s_scenarios": scenarios,
        **{field: daily.metric_ids.get(key) for field, key in _DAILY_METRICS.items()},
        "s2s_persona_labels": {clean_persona_id: _CLEAN_PERSONA_LABEL},
    }


def read_scenario_map(uri: str) -> object:
    """The scenario map infra publishes at ``uri`` (``gs://bucket/key``)."""
    bucket, _, key = uri.removeprefix("gs://").partition("/")
    if not uri.startswith("gs://") or not bucket or not key:
        raise ValueError(f"s2s_scenario_map_uri {uri!r} is not a gs://bucket/key URI")
    raw = gcs.read_json(bucket, key)
    if raw is None:
        raise RuntimeError(f"scenario map {uri} not found")
    return raw


def daily_scenario(raw: object) -> _ScenarioVersion:
    """The daily scenario's live version; its templates take their agents from the registry."""
    if not isinstance(raw, dict):
        raise ValueError("scenario map is not a JSON object")
    return _live_version(_DAILY_SCENARIO, raw.get(_DAILY_SCENARIO))


DAILY_JUDGE = ADHERENCE_SLUGS[_DAILY_SCENARIO]
DAILY_ANCHOR = Metric.CALL_LENGTH


def daily_metrics(scenario: _ScenarioVersion) -> dict[str, tuple[Metric, str]]:
    """Each metric the daily scenario allows that we store: map name to (metric, Coval id).

    A name we don't store has no ``collected`` flag, so it is left out and never managed.
    """
    codes = {"judge": DAILY_JUDGE, **_PLATFORM_METRICS}
    return {
        name: (codes[name], coval_id)
        for name, coval_id in scenario.metric_ids.items()
        if name in codes
    }


def metric_codes(test_set: str, listed: Collection[str] = ()) -> dict[str, Metric]:
    """Our metric for each name ``test_set`` (``name.version``) can list, where we store one.

    ``listed`` is the names the scenario map gives the test set. One that lists a task's
    result is a task, whatever it is called, and its judge is stored as the task's.
    """
    name = test_set.rpartition(".")[0]
    judge = ADHERENCE_SLUGS.get(name) or _CORRAL_JUDGES.get(name)
    if judge is None and _TASK_RESULT in listed:
        judge = Metric.TASK_SPOKEN_BEHAVIOR
    return {
        **_PLATFORM_METRICS,
        **_HARNESS_METRICS,
        **_CORRAL_METRICS,
        **({"judge": judge} if judge else {}),
    }


def with_scenario_map(settings: Settings) -> Settings:
    """``settings`` with its Coval ids taken from the scenario map, when one is configured."""
    uri = settings.s2s_scenario_map_uri.strip()
    if not uri:
        return settings
    raw = read_scenario_map(uri)
    return Settings.model_validate({**settings.model_dump(), **scenario_map_fields(raw)})
