# Copyright 2026 The Coval Benchmarks Authors
# SPDX-License-Identifier: Apache-2.0

"""The S2S fetch queue and the scores the worker moves out of it."""

from __future__ import annotations

from datetime import UTC
from typing import Any

from psycopg_pool import AsyncConnectionPool
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field

from coval_bench.registries import Metric


class Simulation(BaseModel):
    """One simulation Corral started on Coval."""

    model_config = ConfigDict(extra="forbid")

    simulation_id: str = Field(min_length=1)
    provider: str = Field(min_length=1)
    model: str = Field(min_length=1)
    test_set: str = Field(min_length=1)
    test_case: str = Field(min_length=1)
    persona: str = Field(min_length=1)
    started_at: AwareDatetime


class Queued(Simulation):
    """A queued simulation, with what Corral said went wrong with the call if it failed."""

    last_error: str | None = None


class Result(BaseModel):
    """One metric Coval scored for a simulation."""

    simulation_id: str
    metric: str
    value: float
    provider: str
    model: str
    test_set: str
    test_case: str
    persona: str
    started_at: AwareDatetime
    fetched_at: AwareDatetime


async def enqueue(pool: AsyncConnectionPool[Any], simulation: Simulation) -> None:
    """Queue *simulation* for fetching; one already queued is left as it is."""
    async with pool.connection() as conn:
        await conn.execute(
            """
            INSERT INTO benchmarks_v2.s2s_fetch_queue
                (simulation_id, provider, model, test_set, test_case, persona, started_at)
            VALUES (%s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (simulation_id) DO NOTHING
            """,
            (
                simulation.simulation_id,
                simulation.provider,
                simulation.model,
                simulation.test_set,
                simulation.test_case,
                simulation.persona,
                simulation.started_at,
            ),
        )


async def mark_failed(pool: AsyncConnectionPool[Any], simulation_id: str, failure: str) -> None:
    """Record what went wrong with a queued simulation's call; one not queued is ignored."""
    async with pool.connection() as conn:
        await conn.execute(
            "UPDATE benchmarks_v2.s2s_fetch_queue SET last_error = %s WHERE simulation_id = %s",
            (failure, simulation_id),
        )


async def queued(pool: AsyncConnectionPool[Any]) -> list[Queued]:
    """Every simulation still waiting on scores, oldest first."""
    async with pool.connection() as conn:
        rows = await (
            await conn.execute(
                """
                SELECT simulation_id, provider, model, test_set, test_case, persona, started_at,
                       last_error
                FROM benchmarks_v2.s2s_fetch_queue
                ORDER BY started_at
                """
            )
        ).fetchall()
    return [Queued.model_validate(row) for row in rows]


async def save(
    pool: AsyncConnectionPool[Any],
    simulation: Simulation,
    values: dict[str, float],
    *,
    done: bool,
) -> None:
    """Write *simulation*'s scores, replacing any it already has, and dequeue it when *done*."""
    async with pool.connection() as conn, conn.transaction():
        for metric, value in values.items():
            await conn.execute(
                """
                INSERT INTO benchmarks_v2.s2s_results
                    (simulation_id, metric, value, provider, model, test_set,
                     test_case, persona, started_at)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (simulation_id, metric)
                    DO UPDATE SET value = EXCLUDED.value, fetched_at = now()
                """,
                (
                    simulation.simulation_id,
                    metric,
                    value,
                    simulation.provider,
                    simulation.model,
                    simulation.test_set,
                    simulation.test_case,
                    simulation.persona,
                    simulation.started_at,
                ),
            )
        if done:
            await conn.execute(
                "DELETE FROM benchmarks_v2.s2s_fetch_queue WHERE simulation_id = %s",
                (simulation.simulation_id,),
            )


async def discard(pool: AsyncConnectionPool[Any], simulation_id: str) -> None:
    """Dequeue a simulation and delete any scores it already has."""
    async with pool.connection() as conn, conn.transaction():
        await conn.execute(
            "DELETE FROM benchmarks_v2.s2s_results WHERE simulation_id = %s", (simulation_id,)
        )
        await conn.execute(
            "DELETE FROM benchmarks_v2.s2s_fetch_queue WHERE simulation_id = %s", (simulation_id,)
        )


async def results(
    pool: AsyncConnectionPool[Any], *, model: str | None, test_set: str | None, limit: int
) -> list[Result]:
    """The newest scores, up to *limit* rows, for one *model* or *test_set* when given.

    Only rows stored under one of our metric codes come back.
    """
    async with pool.connection() as conn:
        rows = await (
            await conn.execute(
                """
                SELECT simulation_id, metric, value, provider, model, test_set,
                       test_case, persona, started_at, fetched_at
                FROM benchmarks_v2.s2s_results
                WHERE (%(model)s::text IS NULL OR model = %(model)s)
                  AND (%(test_set)s::text IS NULL OR test_set = %(test_set)s)
                  AND value NOT IN ('NaN', 'Infinity', '-Infinity')
                  AND metric = ANY(%(metrics)s)
                ORDER BY started_at DESC, simulation_id, metric
                LIMIT %(limit)s
                """,
                {
                    "model": model,
                    "test_set": test_set,
                    "limit": limit,
                    "metrics": [metric.value for metric in Metric],
                },
            )
        ).fetchall()
    return [
        Result.model_validate(
            {
                **row,
                "started_at": row["started_at"].astimezone(UTC),
                "fetched_at": row["fetched_at"].astimezone(UTC),
            }
        )
        for row in rows
    ]
