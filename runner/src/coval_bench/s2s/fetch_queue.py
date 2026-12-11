# Copyright 2026 The Coval Benchmarks Authors
# SPDX-License-Identifier: Apache-2.0

"""Move scores for queued simulations from Coval into ``s2s_results`` (hourly Cloud Run job).

A score is stored under our metric's code and on our scale, using the same names and
conversions as the run fetch; a metric we have no code for is left out. A simulation
leaves the queue once each metric we store has a score, was skipped by Coval or got an
UNKNOWN verdict, or a day after it started. One whose test set isn't in the scenario
map waits out the day.
"""

from __future__ import annotations

import asyncio
import math
from datetime import UTC, datetime, timedelta
from typing import Any

import click
import httpx
import structlog
from psycopg_pool import AsyncConnectionPool
from pydantic import BaseModel, TypeAdapter, field_validator

from coval_bench.config import get_settings
from coval_bench.db.conn import lifespan_pool
from coval_bench.db.s2s_store import queued, save
from coval_bench.logging import configure_logging
from coval_bench.s2s.coval_runs import coval_client
from coval_bench.s2s.rows import VALUE_MAPPERS, InvalidInstructionVerdict
from coval_bench.s2s.scenario_map import metric_codes, read_scenario_map

logger = structlog.get_logger("coval_bench.s2s.fetch_queue")

GIVE_UP_AFTER = timedelta(days=1)


class _TestSet(BaseModel):
    metric_ids: dict[str, str] = {}


def metric_names(scenario_map: object) -> dict[str, dict[str, str]]:
    """Each test set's Coval metric ids and the scenario map's name for them."""
    scenarios = TypeAdapter(dict[str, dict[str, _TestSet]]).validate_python(scenario_map)
    return {
        f"{scenario}.{version}": {coval_id: name for name, coval_id in test_set.metric_ids.items()}
        for scenario, versions in scenarios.items()
        for version, test_set in versions.items()
    }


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
        ids = names.get(simulation.test_set, {})
        codes = metric_codes(simulation.test_set)
        values: dict[str, float] = {}
        unsettled = not metrics
        for metric in metrics:
            code = codes.get(ids.get(metric.metric_id, ""))
            if code is None or (metric.value is None and metric.status == "SKIPPED"):
                continue
            score: float | None = None
            try:
                converted = VALUE_MAPPERS[code](metric.value)
            except InvalidInstructionVerdict:
                pass
            else:
                if converted is None:
                    continue
                score = converted[0]
            if score is None:
                unsettled = True
                if metric.value is not None:
                    logger.warning(
                        "s2s_value_invalid",
                        simulation_id=simulation.simulation_id,
                        metric=code.value,
                        value=str(metric.value),
                    )
                continue
            values[code.value] = score
        scored = not unsettled and simulation.test_set in names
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
