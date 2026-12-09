# Copyright 2026 The Coval Benchmarks Authors
# SPDX-License-Identifier: Apache-2.0

"""Move scores for queued simulations from Coval into ``s2s_results`` (hourly Cloud Run job).

A simulation leaves the queue once every metric Coval lists for it has a value, or a
day after it started. Only finite numbers are stored, keyed by Coval's metric id.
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
from pydantic import BaseModel, field_validator

from coval_bench.config import get_settings
from coval_bench.db.conn import lifespan_pool
from coval_bench.db.s2s_store import queued, save
from coval_bench.logging import configure_logging
from coval_bench.s2s.coval_runs import coval_client

logger = structlog.get_logger("coval_bench.s2s.fetch_queue")

GIVE_UP_AFTER = timedelta(days=1)


class _Metric(BaseModel):
    metric_id: str
    value: float | str | list[Any] | None = None

    @field_validator("value")
    @classmethod
    def _not_a_number_is_unscored(cls, value: object) -> object:
        return None if isinstance(value, float) and not math.isfinite(value) else value


class _Metrics(BaseModel):
    """Coval's reply to ``GET /simulations/{id}/metrics``."""

    metrics: list[_Metric] = []


async def fetch_queued(
    pool: AsyncConnectionPool[Any], client: httpx.AsyncClient, now: datetime
) -> None:
    """One pass over the queue."""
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
        values = {m.metric_id: float(m.value) for m in metrics if isinstance(m.value, int | float)}
        scored = bool(metrics) and all(m.value is not None for m in metrics)
        if expired and not scored:
            logger.warning("s2s_fetch_gave_up", simulation_id=simulation.simulation_id)
        await save(pool, simulation, values, done=scored or expired)


async def _main() -> None:
    settings = get_settings()
    async with lifespan_pool(settings) as pool, coval_client(settings) as client:
        await fetch_queued(pool, client, datetime.now(UTC))


@click.command(name="fetch-s2s-queue")
def fetch_s2s_queue() -> None:
    """Fetch scores for every queued S2S simulation from Coval."""
    configure_logging(level=get_settings().log_level)
    asyncio.run(_main())
