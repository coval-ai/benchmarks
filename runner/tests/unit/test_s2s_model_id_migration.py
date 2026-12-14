# Copyright 2026 The Coval Benchmarks Authors
# SPDX-License-Identifier: Apache-2.0
"""S2S rows move from a provider and model name to the model's id."""

from __future__ import annotations

from typing import Any

import psycopg
from alembic import command
from alembic.config import Config
from psycopg import sql
from pytest_postgresql.factories import postgresql

from .conftest import _INI_PATH, async_dsn

model_id_pg = postgresql("pg_proc")


def _config(conn: psycopg.Connection[Any]) -> Config:
    conn.commit()
    config = Config(str(_INI_PATH))
    config.set_main_option(
        "sqlalchemy.url", async_dsn(conn).replace("postgresql://", "postgresql+psycopg://")
    )
    config.attributes["allow_metric_code_cleanup"] = True
    return config


def _rows(conn: psycopg.Connection[Any], table: str) -> list[tuple[Any, ...]]:
    return conn.execute(
        sql.SQL(
            "SELECT t.simulation_id, m.provider, m.model FROM benchmarks_v2.{} t"
            " JOIN benchmarks_v2.models m ON m.id = t.model_id ORDER BY t.simulation_id"
        ).format(sql.Identifier(table))
    ).fetchall()


def test_rows_follow_their_model_and_unregistered_ones_are_dropped(
    model_id_pg: psycopg.Connection[Any],
) -> None:
    config = _config(model_id_pg)
    command.upgrade(config, "20261211_0081")
    model_id_pg.execute(
        "INSERT INTO benchmarks_v2.models (modality, provider, model, updated_by_user_id)"
        " VALUES ('S2S', 'openai', 'gpt-realtime-2', 'tests'),"
        " ('TTS', 'openai', 'gpt-realtime-2', 'tests')"
    )
    for simulation_id, model in (("sim-1", "gpt-realtime-2"), ("sim-2", "not-registered")):
        model_id_pg.execute(
            "INSERT INTO benchmarks_v2.s2s_fetch_queue"
            " (simulation_id, provider, model, test_set, test_case, persona, started_at)"
            " VALUES (%s, 'openai', %s, 'workflow-bank.v1', 'email-1', 'calm', now())",
            (simulation_id, model),
        )
        model_id_pg.execute(
            "INSERT INTO benchmarks_v2.s2s_results (simulation_id, metric, value, provider,"
            " model, test_set, test_case, persona, started_at)"
            " VALUES (%s, 'V2V', 812.5, 'openai', %s, 'workflow-bank.v1', 'email-1', 'calm',"
            " now())",
            (simulation_id, model),
        )

    command.upgrade(_config(model_id_pg), "20261214_0082")
    model_id_pg.execute(
        "UPDATE benchmarks_v2.models SET model = 'gpt-realtime-3'"
        " WHERE modality = 'S2S' AND provider = 'openai' AND model = 'gpt-realtime-2'"
    )

    kept = [("sim-1", "openai", "gpt-realtime-3")]
    assert _rows(model_id_pg, "s2s_fetch_queue") == kept
    assert _rows(model_id_pg, "s2s_results") == kept
