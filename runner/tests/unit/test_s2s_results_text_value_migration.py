# Copyright 2026 The Coval Benchmarks Authors
# SPDX-License-Identifier: Apache-2.0
"""An S2S result holds a number or a word."""

from __future__ import annotations

from typing import Any

import psycopg
import pytest
from alembic import command
from alembic.config import Config
from pytest_postgresql.factories import postgresql

from .conftest import _INI_PATH, async_dsn

text_value_pg = postgresql("pg_proc")

_INSERT_NUMBER = (
    "INSERT INTO benchmarks_v2.s2s_results (simulation_id, metric, value, model_id,"
    " test_set, test_case, persona, started_at)"
    " VALUES (%s, 'V2V', %s,"
    " (SELECT id FROM benchmarks_v2.models WHERE model = 'text-value-test'),"
    " 'cut-off.v1', 'case-1', 'calm', now())"
)
_INSERT = (
    "INSERT INTO benchmarks_v2.s2s_results (simulation_id, metric, value, text_value,"
    " model_id, test_set, test_case, persona, started_at)"
    " VALUES (%s, 'EndReason', %s, %s,"
    " (SELECT id FROM benchmarks_v2.models WHERE model = 'text-value-test'),"
    " 'cut-off.v1', 'case-1', 'calm', now())"
)


def _config(conn: psycopg.Connection[Any]) -> Config:
    conn.commit()
    config = Config(str(_INI_PATH))
    config.set_main_option(
        "sqlalchemy.url", async_dsn(conn).replace("postgresql://", "postgresql+psycopg://")
    )
    config.attributes["allow_metric_code_cleanup"] = True
    return config


def test_a_result_holds_a_number_or_a_word(text_value_pg: psycopg.Connection[Any]) -> None:
    command.upgrade(_config(text_value_pg), "20261218_0084")
    text_value_pg.execute(
        "INSERT INTO benchmarks_v2.models (modality, provider, model, updated_by_user_id)"
        " VALUES ('S2S', 'openai', 'text-value-test', 'tests')"
    )
    text_value_pg.execute(_INSERT_NUMBER, ("sim-1", 812.5))

    command.upgrade(_config(text_value_pg), "20261218_0085")

    text_value_pg.execute(_INSERT, ("sim-1", None, "SCRIPT_DIVERGED"))
    text_value_pg.commit()
    assert text_value_pg.execute(
        "SELECT metric, value, text_value FROM benchmarks_v2.s2s_results ORDER BY metric"
    ).fetchall() == [("EndReason", None, "SCRIPT_DIVERGED"), ("V2V", 812.5, None)]
    for value, text_value in ((1.0, "SCRIPT_DIVERGED"), (None, None), (None, "")):
        with pytest.raises(psycopg.errors.CheckViolation):
            text_value_pg.execute(_INSERT, ("sim-2", value, text_value))
        text_value_pg.rollback()

    command.downgrade(_config(text_value_pg), "20261218_0084")

    assert text_value_pg.execute(
        "SELECT simulation_id, metric, value FROM benchmarks_v2.s2s_results"
    ).fetchall() == [("sim-1", "V2V", 812.5)]
    with pytest.raises(psycopg.errors.NotNullViolation):
        text_value_pg.execute(_INSERT_NUMBER, ("sim-2", None))
