# Copyright 2026 The Coval Benchmarks Authors
# SPDX-License-Identifier: Apache-2.0
"""The switches migration starts both switches where ``collected`` was."""

from __future__ import annotations

from typing import Any

import psycopg
from alembic import command
from alembic.config import Config
from pytest_postgresql.factories import postgresql

from .conftest import _INI_PATH, async_dsn

switches_pg = postgresql("pg_proc")


def _migrate(conn: psycopg.Connection[Any], revision: str) -> None:
    conn.commit()
    config = Config(str(_INI_PATH))
    config.set_main_option(
        "sqlalchemy.url", async_dsn(conn).replace("postgresql://", "postgresql+psycopg://")
    )
    config.attributes["allow_metric_code_cleanup"] = True
    command.upgrade(config, revision)


def test_both_switches_start_where_collected_was_and_collected_follows_them(
    switches_pg: psycopg.Connection[Any],
) -> None:
    _migrate(switches_pg, "20261208_0076")
    switches_pg.execute(
        """INSERT INTO benchmarks_v2.models
               (modality, provider, model, collected, updated_by_user_id)
           VALUES ('STT', 'switchhost', 'on', true, 'tests'),
                  ('STT', 'switchhost', 'off', false, 'tests')"""
    )

    _migrate(switches_pg, "20261208_0077")
    switches_pg.execute(
        "UPDATE benchmarks_v2.models SET latency = false"
        " WHERE provider = 'switchhost' AND model = 'on'"
    )

    rows = switches_pg.execute(
        "SELECT model, latency, quality, collected FROM benchmarks_v2.models"
        " WHERE provider = 'switchhost' ORDER BY model"
    ).fetchall()
    assert rows == [("off", False, False, False), ("on", False, True, True)]
