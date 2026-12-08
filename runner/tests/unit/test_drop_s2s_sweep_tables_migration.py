# Copyright 2026 The Coval Benchmarks Authors
# SPDX-License-Identifier: Apache-2.0
"""The S2S sweep tables are dropped, and a downgrade puts them back."""

from __future__ import annotations

from typing import Any

import psycopg
from alembic import command
from alembic.config import Config
from pytest_postgresql.factories import postgresql

from .conftest import _INI_PATH, async_dsn

s2s_pg = postgresql("pg_proc")


def _config(conn: psycopg.Connection[Any]) -> Config:
    conn.commit()
    config = Config(str(_INI_PATH))
    config.set_main_option(
        "sqlalchemy.url", async_dsn(conn).replace("postgresql://", "postgresql+psycopg://")
    )
    config.attributes["allow_metric_code_cleanup"] = True
    return config


def _sweep_tables(conn: psycopg.Connection[Any]) -> list[str]:
    rows = conn.execute(
        "SELECT table_name FROM information_schema.tables"
        " WHERE table_schema = 'benchmarks_v2' AND table_name LIKE 's2s\\_%'"
        " ORDER BY table_name"
    ).fetchall()
    return [row[0] for row in rows]


def test_the_sweep_tables_are_dropped_and_come_back(s2s_pg: psycopg.Connection[Any]) -> None:
    config = _config(s2s_pg)

    command.upgrade(config, "20261208_0076")
    assert _sweep_tables(s2s_pg) == []

    command.downgrade(config, "20261204_0075")
    assert _sweep_tables(s2s_pg) == ["s2s_queue", "s2s_results", "s2s_scores"]
