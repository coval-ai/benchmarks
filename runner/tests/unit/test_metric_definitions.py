# Copyright 2026 The Coval Benchmarks Authors
# SPDX-License-Identifier: Apache-2.0
"""Metric identities retain references without changing raw metric codes."""

import asyncio
from enum import StrEnum
from typing import Any, cast

import psycopg
import pytest
from pytest_postgresql.factories import postgresql

from coval_bench.db.metric_definitions import (
    register_metric_definitions,
)
from coval_bench.registries.metrics import (
    METRIC_SPECS,
    Metric,
)

from .conftest import apply_migrations, open_pool

metric_pg = postgresql("pg_proc")

# seeded codes the registry doesn't have; metric rows can't be deleted
_RETIRED = {"SemDistMiniLM": "SemDist (MiniLM)"}

_INSERT_BUCKET = """
INSERT INTO benchmarks_v2.dashboard_rollups
(provider, model, benchmark, dataset_id, metric_id, metric_version, evaluation_variant,
 value_key, grain, bucket_at, min_value, p25, p50, p75, p90, p95, max_value,
 value_sum, sample_count, latest_run_at)
VALUES ('p', 'm', 'STT', 'd', %s, %s, %s, 'primary', '1h', '2026-09-14 12:00:00+00',
        10, 10, 10, 10, 10, 10, 10, 10, 1, '2026-09-14 12:00:00+00')
"""


def test_frozen_seeds_have_generated_ids_and_current_display_names(
    metric_pg: psycopg.Connection[Any],
) -> None:
    apply_migrations(metric_pg)
    rows = metric_pg.execute("SELECT id, code, display_name FROM benchmarks_v2.metrics").fetchall()
    assert len(rows) == 28
    assert len({row[0] for row in rows}) == 28
    assert all(isinstance(row[0], int) and row[0] > 0 for row in rows)
    assert {row[1]: row[2] for row in rows} == _RETIRED | {
        metric.value: spec.display_name for metric, spec in METRIC_SPECS.items()
    }
    identity = metric_pg.execute(
        """SELECT data_type, identity_generation FROM information_schema.columns
           WHERE table_schema='benchmarks_v2' AND table_name='metrics' AND column_name='id'"""
    ).fetchone()
    assert identity == ("bigint", "ALWAYS")
    for table in (
        "dashboard_rollups",
        "results_24h",
        "results_7d",
        "results_30d",
    ):
        columns = metric_pg.execute(
            """SELECT attname FROM pg_attribute
               WHERE attrelid=%s::regclass AND attnum>0 AND NOT attisdropped""",
            (f"benchmarks_v2.{table}",),
        ).fetchall()
        assert ("metric_id",) in columns
        assert (("metric_type",) in columns) == table.startswith("results_")


@pytest.mark.parametrize(
    "statement",
    [
        "UPDATE benchmarks_v2.metrics SET code='Renamed' WHERE code='WER'",
        "UPDATE benchmarks_v2.metrics SET id=DEFAULT WHERE code='WER'",
        "DELETE FROM benchmarks_v2.metrics WHERE code='WER'",
        "TRUNCATE benchmarks_v2.metrics CASCADE",
    ],
)
def test_identity_and_retention_are_enforced(
    metric_pg: psycopg.Connection[Any], statement: str
) -> None:
    apply_migrations(metric_pg)
    metric_pg.autocommit = True
    before = metric_pg.execute("SELECT id, code FROM benchmarks_v2.metrics ORDER BY id").fetchall()
    with pytest.raises(psycopg.errors.CheckViolation), metric_pg.transaction():
        metric_pg.execute(statement)  # ty: ignore[no-matching-overload]
    assert (
        metric_pg.execute("SELECT id, code FROM benchmarks_v2.metrics ORDER BY id").fetchall()
        == before
    )


def test_visibility_hides_internal_metrics_and_new_ones(
    metric_pg: psycopg.Connection[Any],
) -> None:
    apply_migrations(metric_pg)
    metric_pg.autocommit = True
    levels = dict(
        metric_pg.execute("SELECT code, visibility FROM benchmarks_v2.metrics").fetchall()
    )
    assert {code for code, level in levels.items() if level == "coval"} == {
        "InterruptionCueLanded",
        "InterruptionYielded",
        "BackchannelContinued",
        "InterruptionRate",
        "CharacterErrorRate",
        "ToolCallCount",
        "STT_TTS_CER",
        "CorralTurnLatency",
        "RepliedAfterInterruption",
        "StayedInRole",
        "UsedCorrectedNumber",
        "TaskCompleted",
        "TaskSpokenBehavior",
    }
    assert set(levels.values()) == {"public", "coval"}
    metric_pg.execute(
        "INSERT INTO benchmarks_v2.metrics (code, display_name) VALUES ('Fresh', 'Fresh')"
    )
    assert metric_pg.execute(
        "SELECT visibility, collected FROM benchmarks_v2.metrics WHERE code = 'Fresh'"
    ).fetchone() == ("coval", True)
    assert {
        row[0]
        for row in metric_pg.execute(
            "SELECT code FROM benchmarks_v2.metrics WHERE NOT collected"
        ).fetchall()
    } == {"SemDistMiniLM", "JudgeJev", "ExpectedBehaviorAdherence"}
    with pytest.raises(psycopg.errors.CheckViolation), metric_pg.transaction():
        metric_pg.execute("UPDATE benchmarks_v2.metrics SET visibility = 'secret'")
    assert metric_pg.execute(
        "SELECT count(*) FROM benchmarks_v2.metrics WHERE shared_with IS NOT NULL"
    ).fetchone() == (0,)
    metric_pg.execute(
        "UPDATE benchmarks_v2.metrics SET shared_with = '{acme,globex}' WHERE code = 'Fresh'"
    )
    assert metric_pg.execute(
        "SELECT shared_with FROM benchmarks_v2.metrics WHERE code = 'Fresh'"
    ).fetchone() == (["acme", "globex"],)


def test_bucket_foreign_key_and_version_variant_identity(
    metric_pg: psycopg.Connection[Any],
) -> None:
    apply_migrations(metric_pg)
    metric_pg.autocommit = True
    row = metric_pg.execute("SELECT id FROM benchmarks_v2.metrics WHERE code='WER'").fetchone()
    assert row is not None
    metric_id = row[0]
    for version, variant in (("v1", "default"), ("v2", "default"), ("v1", "candidate")):
        metric_pg.execute(_INSERT_BUCKET, (metric_id, version, variant))
    assert metric_pg.execute("SELECT count(*) FROM benchmarks_v2.dashboard_rollups").fetchone() == (
        3,
    )
    with pytest.raises(psycopg.errors.ForeignKeyViolation), metric_pg.transaction():
        metric_pg.execute(_INSERT_BUCKET, (-1, "v1", "default"))
    with pytest.raises(psycopg.errors.UniqueViolation), metric_pg.transaction():
        metric_pg.execute(_INSERT_BUCKET, (metric_id, "v1", "default"))
    with pytest.raises(psycopg.errors.ForeignKeyViolation), metric_pg.transaction():
        metric_pg.execute("SELECT benchmarks_v2.metric_id_for_code('UnregisteredMetric')")


@pytest.mark.asyncio
async def test_registration_retains_ids_and_deliberate_display_changes(
    metric_pg: psycopg.Connection[Any],
) -> None:
    apply_migrations(metric_pg)
    metric_pg.autocommit = True
    pool = await open_pool(metric_pg)
    try:
        async with pool.connection() as conn, conn.transaction():
            before = await register_metric_definitions(conn)
            await conn.execute(
                "UPDATE benchmarks_v2.metrics SET display_name='Error rate' WHERE code='WER'"
            )
            after = await register_metric_definitions(conn)
            assert after == before
            label = await (
                await conn.execute(
                    "SELECT display_name FROM benchmarks_v2.metrics WHERE code='WER'"
                )
            ).fetchone()
            assert label == {"display_name": "Error rate"}
    finally:
        await pool.close()


@pytest.mark.asyncio
async def test_concurrent_registration_uses_one_catalog_identity(
    metric_pg: psycopg.Connection[Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FutureMetric(StrEnum):
        VALUE = "ConcurrentMetric"

    apply_migrations(metric_pg)
    metric_pg.autocommit = True
    monkeypatch.setitem(
        METRIC_SPECS,
        cast(Metric, FutureMetric.VALUE),
        METRIC_SPECS[Metric.TTFT].model_copy(update={"display_name": "Concurrent metric"}),
    )
    pool = await open_pool(metric_pg)
    barrier = asyncio.Barrier(2)

    async def allocate() -> int:
        async with pool.connection() as conn, conn.transaction():
            await barrier.wait()
            return (await register_metric_definitions(conn))[FutureMetric.VALUE]

    try:
        first, second = await asyncio.wait_for(asyncio.gather(allocate(), allocate()), timeout=5)
    finally:
        await pool.close()
    assert first == second
    assert metric_pg.execute(
        "SELECT id,display_name FROM benchmarks_v2.metrics WHERE code='ConcurrentMetric'"
    ).fetchall() == [(first, "Concurrent metric")]
