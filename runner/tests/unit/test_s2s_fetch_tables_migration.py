# Copyright 2026 The Coval Benchmarks Authors
# SPDX-License-Identifier: Apache-2.0
"""A simulation waits in the fetch queue, then its scores land one row per metric."""

from __future__ import annotations

from typing import Any

import psycopg
from alembic import command
from alembic.config import Config
from pytest_postgresql.factories import postgresql

from .conftest import _INI_PATH, async_dsn

s2s_pg = postgresql("pg_proc")

SIMULATION = ("sim-1", "openai", "gpt-realtime-2", "workflow-bank.v1", "email-1", "calm")
STARTED_AT = "2026-12-08T09:00:00Z"


def _config(conn: psycopg.Connection[Any]) -> Config:
    conn.commit()
    config = Config(str(_INI_PATH))
    config.set_main_option(
        "sqlalchemy.url", async_dsn(conn).replace("postgresql://", "postgresql+psycopg://")
    )
    config.attributes["allow_metric_code_cleanup"] = True
    return config


def _enqueue(conn: psycopg.Connection[Any]) -> None:
    conn.execute(
        "INSERT INTO benchmarks_v2.s2s_fetch_queue"
        " (simulation_id, provider, model, test_set, test_case, persona, started_at)"
        " VALUES (%s, %s, %s, %s, %s, %s, %s)",
        (*SIMULATION, STARTED_AT),
    )


def _store(conn: psycopg.Connection[Any], metric: str, value: float) -> None:
    conn.execute(
        "INSERT INTO benchmarks_v2.s2s_results"
        " (simulation_id, metric, value, provider, model, test_set, test_case, persona, started_at)"
        " VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)",
        (SIMULATION[0], metric, value, *SIMULATION[1:], STARTED_AT),
    )


def test_a_simulation_goes_from_the_queue_to_scored_rows(s2s_pg: psycopg.Connection[Any]) -> None:
    command.upgrade(_config(s2s_pg), "20261208_0078")

    _enqueue(s2s_pg)
    _store(s2s_pg, "task_completion", 1.0)
    _store(s2s_pg, "latency", 812.5)
    s2s_pg.execute("DELETE FROM benchmarks_v2.s2s_fetch_queue WHERE simulation_id = 'sim-1'")
    s2s_pg.commit()

    rows = s2s_pg.execute(
        "SELECT metric, value, model, test_set FROM benchmarks_v2.s2s_results ORDER BY metric"
    ).fetchall()
    assert rows == [
        ("latency", 812.5, "gpt-realtime-2", "workflow-bank.v1"),
        ("task_completion", 1.0, "gpt-realtime-2", "workflow-bank.v1"),
    ]


def test_the_tables_come_back_out(s2s_pg: psycopg.Connection[Any]) -> None:
    config = _config(s2s_pg)
    command.upgrade(config, "20261208_0078")

    command.downgrade(config, "20261208_0077")

    left = s2s_pg.execute(
        "SELECT count(*) FROM information_schema.tables"
        " WHERE table_schema = 'benchmarks_v2'"
        " AND table_name IN ('s2s_fetch_queue', 's2s_results')"
    ).fetchone()
    assert left == (0,)
