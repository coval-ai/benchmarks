# Copyright 2026 The Coval Benchmarks Authors
# SPDX-License-Identifier: Apache-2.0

"""``MetricStore``: reads and staff writes of each metric's visibility and collected flag."""

from __future__ import annotations

from collections.abc import Iterable

import psycopg
import psycopg.rows
from psycopg_pool import AsyncConnectionPool
from pydantic import BaseModel

from coval_bench.config import Settings
from coval_bench.registries import Visibility
from coval_bench.registries.metrics import Metric

MetricPool = AsyncConnectionPool[psycopg.AsyncConnection[psycopg.rows.DictRow]]

_COLUMNS = "code, display_name, visibility, collected, shared_with"


class RegisteredMetric(BaseModel):
    code: str
    display_name: str
    visibility: Visibility
    collected: bool
    shared_with: list[str] | None = None


def switched_on(metrics: Iterable[RegisteredMetric]) -> frozenset[str]:
    """The codes a run can score: every collected one, and any of ours with no row yet."""
    rows = list(metrics)
    known = {m.code for m in rows}
    return frozenset(
        {m.code for m in rows if m.collected} | {m.value for m in Metric if m.value not in known}
    )


class MetricStore:
    """Per-pool persistence helper for metrics."""

    def __init__(self, pool: MetricPool) -> None:
        self._pool = pool

    async def metrics(self) -> list[RegisteredMetric]:
        """Every metric; ``shared_with`` reads as unset while its column is missing."""
        async with self._pool.connection() as conn:
            try:
                rows = await (
                    await conn.execute(
                        f"SELECT {_COLUMNS} FROM benchmarks_v2.metrics ORDER BY code"  # noqa: S608
                    )
                ).fetchall()
            except psycopg.errors.UndefinedColumn:
                await conn.rollback()
                rows = await (
                    await conn.execute(
                        "SELECT code, display_name, visibility, collected"
                        " FROM benchmarks_v2.metrics ORDER BY code"
                    )
                ).fetchall()
        return [RegisteredMetric.model_validate(dict(row)) for row in rows]

    async def update(
        self,
        code: str,
        *,
        visibility: Visibility | None,
        collected: bool | None,
        shared_with: list[str] | None = None,
        set_shared_with: bool = False,
    ) -> tuple[RegisteredMetric, RegisteredMetric] | None:
        """Change the fields that are given; ``shared_with`` only with ``set_shared_with``.

        A metric that ends up below or above the partner level loses its list in the same
        statement, so two writes at once can't leave a list on one. Returns the metric
        before and after, or None when there is no such metric.
        """
        sql = """
            WITH before AS (
                SELECT code, display_name, visibility, collected, shared_with
                FROM benchmarks_v2.metrics WHERE code = %s
                FOR UPDATE
            )
            UPDATE benchmarks_v2.metrics m
            SET visibility = COALESCE(%s, m.visibility), collected = COALESCE(%s, m.collected),
                shared_with = CASE
                    WHEN COALESCE(%s, m.visibility) <> 'partner' THEN NULL
                    WHEN %s THEN %s::text[]
                    ELSE m.shared_with
                END
            FROM before
            WHERE m.code = before.code
            RETURNING m.code, m.display_name, m.visibility, m.collected, m.shared_with,
                      before.visibility AS was_visibility, before.collected AS was_collected,
                      before.shared_with AS was_shared_with
        """
        async with self._pool.connection() as conn:
            row = await (
                await conn.execute(
                    sql, (code, visibility, collected, visibility, set_shared_with, shared_with)
                )
            ).fetchone()
        if row is None:
            return None
        after = RegisteredMetric.model_validate(dict(row))
        before = after.model_copy(
            update={
                "visibility": row["was_visibility"],
                "collected": row["was_collected"],
                "shared_with": row["was_shared_with"],
            }
        )
        return before, after


def load_collected_metrics(settings: Settings) -> frozenset[str]:
    """The codes of the collected metrics, read through a short-lived pool, for a job."""
    import asyncio

    from coval_bench.db.conn import lifespan_pool

    async def _load() -> frozenset[str]:
        async with lifespan_pool(settings) as pool:
            return frozenset(m.code for m in await MetricStore(pool).metrics() if m.collected)

    return asyncio.run(_load())
