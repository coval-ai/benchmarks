# Copyright 2026 The Coval Benchmarks Authors
# SPDX-License-Identifier: Apache-2.0

"""Move scores for queued simulations from Coval into ``s2s_results`` (hourly Cloud Run job).

A score is stored under our metric's name and on our scale; a metric the scenario map
doesn't name, or one ``SCORES`` has no entry for, is left out. A simulation leaves the
queue once every metric we store has a value or was skipped by Coval, or a day after
it started.
"""

from __future__ import annotations

import asyncio
import math
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from typing import Any

import click
import httpx
import structlog
from psycopg_pool import AsyncConnectionPool
from pydantic import BaseModel, TypeAdapter, ValidationError, field_validator

from coval_bench.config import get_settings
from coval_bench.db.conn import lifespan_pool
from coval_bench.db.s2s_store import queued, save
from coval_bench.logging import configure_logging
from coval_bench.registries import Metric
from coval_bench.s2s.conditions import ADHERENCE_SLUGS
from coval_bench.s2s.coval_runs import coval_client
from coval_bench.s2s.rows import InvalidInstructionVerdict, instruction_value
from coval_bench.s2s.scenario_map import read_scenario_map

logger = structlog.get_logger("coval_bench.s2s.fetch_queue")

GIVE_UP_AFTER = timedelta(days=1)


Raw = float | str | list[Any] | None
Convert = Callable[[Raw], float | None]


def _number(scale: float = 1.0, digits: int | None = None) -> Convert:
    def convert(raw: Raw) -> float | None:
        if not isinstance(raw, int | float):
            return None
        scaled = float(raw) * scale
        return scaled if digits is None else round(scaled, digits)

    return convert


def _verdict(raw: Raw) -> float | None:
    """YES is 100 and NO is 0; a fraction of behaviors met becomes a percentage."""
    mapped = instruction_value(raw)
    return mapped[0] if mapped else None


_MILLISECONDS = _number(1000, digits=1)

# Scenario map metric name -> the name we store and how Coval's value becomes ours.
SCORES: dict[str, tuple[str, Convert]] = {
    "latency": (Metric.V2V, _MILLISECONDS),
    "call_length": (Metric.CALL_LENGTH, _number()),
    "interruption_rate": (Metric.INTERRUPTION_RATE, _number()),
    "character_error_rate": (Metric.CHARACTER_ERROR_RATE, _number(100)),
    "v2_character_error_rate": (Metric.CHARACTER_ERROR_RATE, _number(100)),
    "tool_call_count": (Metric.TOOL_CALL_COUNT, _number()),
    "gate": (Metric.INTERRUPTION_CUE_LANDED, _number()),
    "yielded": (Metric.INTERRUPTION_YIELDED, _verdict),
    "continued": (Metric.BACKCHANNEL_CONTINUED, _verdict),
    "judge": (Metric.INSTRUCTION_FOLLOWING, _verdict),
    "stop_latency": ("StopLatency", _MILLISECONDS),
    "corral_turn_latency": ("CorralTurnLatency", _number()),
    "corral_call_length": ("CorralCallLength", _number()),
    "both_answered": ("BothAnswered", _verdict),
}


class _TestSet(BaseModel):
    metric_ids: dict[str, str] = {}


def metric_names(scenario_map: object) -> dict[str, dict[str, str]]:
    """Each test set's Coval metric ids and the scenario map's name for them."""
    if not isinstance(scenario_map, dict):
        raise ValueError("scenario map is not a JSON object")
    names: dict[str, dict[str, str]] = {}
    for scenario, raw in scenario_map.items():
        try:
            versions = TypeAdapter(dict[str, _TestSet]).validate_python(raw)
        except ValidationError as exc:
            logger.warning("s2s_scenario_invalid", scenario=scenario, error=str(exc))
            continue
        for version, test_set in versions.items():
            names[f"{scenario}.{version}"] = {
                coval_id: name for name, coval_id in test_set.metric_ids.items()
            }
    return names


class _Metric(BaseModel):
    metric_id: str
    value: float | str | list[Any] | None = None
    status: str | None = None

    @field_validator("value")
    @classmethod
    def _not_a_number_is_unscored(cls, value: object) -> object:
        return None if isinstance(value, float) and not math.isfinite(value) else value


class _Metrics(BaseModel):
    """Coval's reply to ``GET /simulations/{id}/metrics``."""

    metrics: list[_Metric] = []


def _stored_as(test_set: str, name: str) -> str:
    if name == "judge":
        return ADHERENCE_SLUGS.get(test_set.rpartition(".")[0], Metric.INSTRUCTION_FOLLOWING)
    return SCORES[name][0]


async def fetch_queued(
    pool: AsyncConnectionPool[Any],
    client: httpx.AsyncClient,
    now: datetime,
    names: dict[str, dict[str, str]],
) -> None:
    """One pass over the queue. *names* is ``metric_names`` of the scenario map."""
    for simulation in await queued(pool):
        expired = now - simulation.started_at > GIVE_UP_AFTER
        try:
            resp = await client.get(
                f"/simulations/{simulation.simulation_id}/metrics",
                params={"page_size": 1000, "view": "BASIC"},
            )
            resp.raise_for_status()
            metrics = _Metrics.model_validate_json(resp.content).metrics
        except (httpx.HTTPError, ValueError) as exc:
            logger.warning(
                "s2s_fetch_failed", simulation_id=simulation.simulation_id, error=str(exc)
            )
            metrics = []
        test_set_names = names.get(simulation.test_set, {})
        stored = [
            (test_set_names[m.metric_id], m)
            for m in metrics
            if test_set_names.get(m.metric_id) in SCORES
        ]
        values: dict[str, float] = {}
        for name, metric in stored:
            try:
                score = SCORES[name][1](metric.value)
            except InvalidInstructionVerdict as exc:
                logger.warning(
                    "s2s_verdict_invalid",
                    simulation_id=simulation.simulation_id,
                    metric=name,
                    error=str(exc),
                )
                continue
            if score is not None:
                values[_stored_as(simulation.test_set, name)] = score
        scored = bool(stored) and all(
            m.value is not None or m.status == "SKIPPED" for _, m in stored
        )
        if expired and not scored:
            logger.warning(
                "s2s_fetch_gave_up",
                simulation_id=simulation.simulation_id,
                test_set=simulation.test_set,
            )
        await save(pool, simulation, values, done=scored or expired)


async def _main() -> None:
    settings = get_settings()
    names = metric_names(read_scenario_map(settings.s2s_scenario_map_uri.strip()))
    async with lifespan_pool(settings) as pool, coval_client(settings) as client:
        await fetch_queued(pool, client, datetime.now(UTC), names)


@click.command(name="fetch-s2s-queue")
def fetch_s2s_queue() -> None:
    """Fetch scores for every queued S2S simulation from Coval."""
    configure_logging(level=get_settings().log_level)
    asyncio.run(_main())
