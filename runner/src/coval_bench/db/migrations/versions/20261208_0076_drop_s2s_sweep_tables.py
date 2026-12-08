# Copyright 2026 The Coval Benchmarks Authors
# SPDX-License-Identifier: Apache-2.0

"""Drop the S2S sweep tables.

Revision ID: 20261208_0076
Revises:     20261204_0075
Create Date: 2026-12-08

Nothing reads or writes ``s2s_queue``, ``s2s_results`` or ``s2s_scores``.
"""

from __future__ import annotations

from alembic import op

revision = "20261208_0076"
down_revision = "20261204_0075"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("SET LOCAL lock_timeout = '10s'")
    op.execute(
        """
        DROP TABLE benchmarks_v2.s2s_scores;
        DROP TABLE benchmarks_v2.s2s_results;
        DROP TABLE benchmarks_v2.s2s_queue;
        """
    )


def downgrade() -> None:
    op.execute(
        """
        CREATE TABLE benchmarks_v2.s2s_queue (
            sweep_id      BIGINT NOT NULL REFERENCES benchmarks_v2.sweeps (id),
            test_case     TEXT NOT NULL CHECK (test_case <> ''),
            persona       TEXT NOT NULL CHECK (persona <> ''),
            repeat        INTEGER NOT NULL CHECK (repeat >= 1),
            tries_left    INTEGER NOT NULL DEFAULT 3 CHECK (tries_left >= 0),
            last_error    TEXT CHECK (last_error <> ''),
            claimed_at    TIMESTAMPTZ,
            simulation_id TEXT UNIQUE CHECK (simulation_id <> ''),
            PRIMARY KEY (sweep_id, test_case, persona, repeat),
            CHECK (simulation_id IS NULL OR claimed_at IS NOT NULL)
        );

        CREATE TABLE benchmarks_v2.s2s_results (
            id            BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
            sweep_id      BIGINT NOT NULL REFERENCES benchmarks_v2.sweeps (id),
            test_case     TEXT NOT NULL CHECK (test_case <> ''),
            persona       TEXT NOT NULL CHECK (persona <> ''),
            repeat        INTEGER NOT NULL CHECK (repeat >= 1),
            simulation_id TEXT NOT NULL UNIQUE CHECK (simulation_id <> ''),
            created_at    TIMESTAMPTZ NOT NULL DEFAULT now(),
            UNIQUE (sweep_id, test_case, persona, repeat)
        );

        CREATE TABLE benchmarks_v2.s2s_scores (
            id              BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
            s2s_result_id   BIGINT NOT NULL REFERENCES benchmarks_v2.s2s_results (id),
            metric          TEXT NOT NULL CHECK (metric <> ''),
            metric_version  TEXT NOT NULL CHECK (metric_version <> ''),
            value           DOUBLE PRECISION NOT NULL,
            reference_units INTEGER NOT NULL CHECK (reference_units >= 0),
            created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
            UNIQUE (s2s_result_id, metric, metric_version)
        );
        """
    )
