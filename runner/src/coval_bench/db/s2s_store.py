# Copyright 2026 The Coval Benchmarks Authors
# SPDX-License-Identifier: Apache-2.0

"""The S2S fetch queue and the scores the worker moves out of it."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, LiteralString

from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field

from coval_bench.registries import METRIC_SPECS, Metric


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
    """A queued simulation, with what Corral said went wrong with the call if it failed.

    ``provider`` and ``model`` are the model's current names.
    """

    model_id: int
    last_error: str | None = None


class UnknownModel(ValueError):
    """A simulation names a model that has no S2S row."""


class Result(BaseModel):
    """One metric Coval scored for a simulation."""

    simulation_id: str
    metric: str
    value: float | None
    text_value: str | None
    provider: str
    model: str
    test_set: str
    test_case: str
    persona: str
    started_at: AwareDatetime
    fetched_at: AwareDatetime


async def enqueue(pool: AsyncConnectionPool[Any], simulation: Simulation) -> None:
    """Queue *simulation* for fetching; one already queued is left as it is.

    Raises ``UnknownModel`` when its provider and model name no S2S model.
    """
    async with pool.connection() as conn:
        row = await (
            await conn.execute(
                """
                SELECT id FROM benchmarks_v2.models
                WHERE modality = 'S2S' AND provider = %s AND model = %s
                """,
                (simulation.provider, simulation.model),
            )
        ).fetchone()
        if row is None:
            raise UnknownModel(f"no S2S model {simulation.provider}/{simulation.model}")
        await conn.execute(
            """
            INSERT INTO benchmarks_v2.s2s_fetch_queue
                (simulation_id, model_id, test_set, test_case, persona, started_at)
            VALUES (%s, %s, %s, %s, %s, %s)
            ON CONFLICT (simulation_id) DO NOTHING
            """,
            (
                simulation.simulation_id,
                row["id"],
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
                SELECT q.simulation_id, m.provider, m.model, q.model_id, q.test_set,
                       q.test_case, q.persona, q.started_at, q.last_error
                FROM benchmarks_v2.s2s_fetch_queue q
                JOIN benchmarks_v2.models m ON m.id = q.model_id
                ORDER BY q.started_at
                """
            )
        ).fetchall()
    return [Queued.model_validate(row) for row in rows]


async def save(
    pool: AsyncConnectionPool[Any],
    simulation: Queued,
    values: dict[str, float | str],
    *,
    done: bool,
) -> None:
    """Write *simulation*'s scores, replacing any it already has, and dequeue it when *done*.

    A string is stored as the metric's word, anything else as its number.
    """
    async with pool.connection() as conn, conn.transaction():
        for metric, value in values.items():
            await conn.execute(
                """
                INSERT INTO benchmarks_v2.s2s_results
                    (simulation_id, metric, value, text_value, model_id, test_set,
                     test_case, persona, started_at)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (simulation_id, metric)
                    DO UPDATE SET value = EXCLUDED.value, text_value = EXCLUDED.text_value,
                                  fetched_at = now()
                """,
                (
                    simulation.simulation_id,
                    metric,
                    None if isinstance(value, str) else value,
                    value if isinstance(value, str) else None,
                    simulation.model_id,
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
                SELECT r.simulation_id, r.metric, r.value, r.text_value, m.provider, m.model,
                       r.test_set,
                       r.test_case, r.persona, r.started_at, r.fetched_at
                FROM benchmarks_v2.s2s_results r
                JOIN benchmarks_v2.models m ON m.id = r.model_id
                WHERE (%(model)s::text IS NULL OR m.model = %(model)s)
                  AND (%(test_set)s::text IS NULL OR r.test_set = %(test_set)s)
                  AND (r.value IS NULL OR r.value NOT IN ('NaN', 'Infinity', '-Infinity'))
                  AND r.metric = ANY(%(metrics)s)
                ORDER BY r.started_at DESC, r.simulation_id, r.metric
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


_CALLS: LiteralString = """
    FROM benchmarks_v2.s2s_results r
    JOIN benchmarks_v2.models m ON m.id = r.model_id
    CROSS JOIN LATERAL (
        SELECT split_part(r.test_set, '.', 1) AS benchmark,
               substr(r.test_set, strpos(r.test_set || '.', '.') + 1) AS benchmark_version
    ) t
    LEFT JOIN benchmarks_v2.benchmarks b ON b.slug = t.benchmark AND b.modality = 'S2S'
    LEFT JOIN unnest(%(metrics_with_parent)s::text[], %(parents)s::text[]) AS d(metric, parent)
      ON d.metric = r.metric
    WHERE r.started_at >= %(since)s
      AND r.value NOT IN ('NaN', 'Infinity', '-Infinity')
      AND r.metric = ANY(%(metrics)s)
      AND NOT EXISTS (
            SELECT 1 FROM benchmarks_v2.s2s_fetch_queue q
            WHERE q.simulation_id = r.simulation_id)
      AND (d.parent IS NULL OR EXISTS (
            SELECT 1 FROM benchmarks_v2.s2s_results p
            WHERE p.simulation_id = r.simulation_id AND p.metric = d.parent
              AND p.value > 0 AND p.value NOT IN ('NaN', 'Infinity', '-Infinity')))
"""

_SCORES: LiteralString = (
    """
    SELECT m.id AS model_id, m.provider, m.model,
           t.benchmark, t.benchmark_version,
           COALESCE(b.visibility, 'coval') AS benchmark_visibility,
           r.persona AS condition, r.metric,
           avg(r.value) AS mean, stddev_samp(r.value) AS stddev,
           min(r.value) AS min,
           percentile_cont(0.25) WITHIN GROUP (ORDER BY r.value) AS p25,
           percentile_cont(0.5) WITHIN GROUP (ORDER BY r.value) AS p50,
           percentile_cont(0.75) WITHIN GROUP (ORDER BY r.value) AS p75,
           percentile_cont(0.9) WITHIN GROUP (ORDER BY r.value) AS p90,
           percentile_cont(0.95) WITHIN GROUP (ORDER BY r.value) AS p95,
           max(r.value) AS max, count(*) AS sample_count
    """
    + _CALLS
    + """
    GROUP BY GROUPING SETS (
        (m.id, t.benchmark, t.benchmark_version, b.visibility, r.metric, r.persona),
        (m.id, t.benchmark, t.benchmark_version, b.visibility, r.metric)
    )
    ORDER BY m.id, t.benchmark, t.benchmark_version, r.metric, r.persona NULLS FIRST
"""
)

_POINTS: LiteralString = (
    """
    SELECT m.id AS model_id, m.provider, m.model, t.benchmark_version,
           COALESCE(b.visibility, 'coval') AS benchmark_visibility,
           (r.started_at AT TIME ZONE 'UTC')::date AS day,
           CASE WHEN %(fraction)s::float8 IS NULL
                THEN avg(r.value)
                ELSE percentile_cont(COALESCE(%(fraction)s::float8, 0.5))
                     WITHIN GROUP (ORDER BY r.value)
           END AS value,
           count(*) AS sample_count
    """
    + _CALLS
    + """
      AND r.metric = %(metric)s AND t.benchmark = %(benchmark)s
    GROUP BY m.id, t.benchmark_version, b.visibility, 6
    ORDER BY m.id, t.benchmark_version, 6
"""
)


def _calls_since(since: datetime) -> dict[str, Any]:
    """The parameters ``_CALLS`` takes."""
    depends = {
        metric.value: spec.depends_on.value
        for metric, spec in METRIC_SPECS.items()
        if spec.depends_on is not None
    }
    return {
        "since": since,
        "metrics": [metric.value for metric in Metric],
        "metrics_with_parent": list(depends),
        "parents": list(depends.values()),
    }


async def _rows(
    pool: AsyncConnectionPool[Any], query: LiteralString, params: dict[str, Any]
) -> list[dict[str, Any]]:
    async with (
        pool.connection() as conn,
        conn.transaction(),
        conn.cursor(row_factory=dict_row) as cur,
    ):
        await cur.execute("SET LOCAL statement_timeout = '10s'")
        await cur.execute(query, params)
        rows: list[dict[str, Any]] = await cur.fetchall()
        return rows


async def fetch_scores(pool: AsyncConnectionPool[Any], *, since: datetime) -> list[dict[str, Any]]:
    """Stats over the calls started since *since*, per registered model, test set and metric.

    Each group has a row over every persona, with a null ``condition``, and a row per
    persona. A test set is ``<benchmark>.<version>``, split at its first dot, and one with
    no S2S benchmark of that name is at the coval level. A call still in the fetch queue
    is left out. A metric that depends on another counts only the calls where that one is
    above zero. Raises ``QueryCanceled`` after ten seconds.
    """
    return await _rows(pool, _SCORES, _calls_since(since))


async def fetch_score_points(
    pool: AsyncConnectionPool[Any],
    *,
    benchmark: str,
    metric: str,
    since: datetime,
    fraction: float | None = None,
) -> list[dict[str, Any]]:
    """One point per registered model, benchmark version and UTC day since *since*.

    A point is *metric* over the day's calls on *benchmark*, every persona together: the
    mean, or the *fraction* percentile when one is given (1 is the maximum). The calls
    that count are the ones ``fetch_scores`` counts. Raises ``QueryCanceled`` after ten
    seconds.
    """
    params = {"benchmark": benchmark, "metric": metric, "fraction": fraction}
    return await _rows(pool, _POINTS, _calls_since(since) | params)
