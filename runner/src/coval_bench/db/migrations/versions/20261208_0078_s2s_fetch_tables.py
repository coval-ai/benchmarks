# Copyright 2026 The Coval Benchmarks Authors
# SPDX-License-Identifier: Apache-2.0

"""S2S fetch queue and results.

Revision ID: 20261208_0078
Revises:     20261208_0077
Create Date: 2026-12-08

``s2s_fetch_queue`` is one row per simulation Corral started that we haven't
got scores for yet.

``s2s_results`` is one row per simulation and scored metric. It repeats what we
know about the simulation so the API can read it without a join. A metric Coval
couldn't score gets no row.
"""

from __future__ import annotations

from alembic import op

revision = "20261208_0078"
down_revision = "20261208_0077"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute(
        """
        CREATE TABLE benchmarks_v2.s2s_fetch_queue (
            simulation_id TEXT PRIMARY KEY CHECK (simulation_id <> ''),
            provider      TEXT NOT NULL CHECK (provider <> ''),
            model         TEXT NOT NULL CHECK (model <> ''),
            test_set      TEXT NOT NULL CHECK (test_set <> ''),
            test_case     TEXT NOT NULL CHECK (test_case <> ''),
            persona       TEXT NOT NULL CHECK (persona <> ''),
            started_at    TIMESTAMPTZ NOT NULL,
            last_error    TEXT CHECK (last_error <> '')
        );

        CREATE TABLE benchmarks_v2.s2s_results (
            simulation_id TEXT NOT NULL CHECK (simulation_id <> ''),
            metric        TEXT NOT NULL CHECK (metric <> ''),
            value         DOUBLE PRECISION NOT NULL,
            provider      TEXT NOT NULL CHECK (provider <> ''),
            model         TEXT NOT NULL CHECK (model <> ''),
            test_set      TEXT NOT NULL CHECK (test_set <> ''),
            test_case     TEXT NOT NULL CHECK (test_case <> ''),
            persona       TEXT NOT NULL CHECK (persona <> ''),
            started_at    TIMESTAMPTZ NOT NULL,
            fetched_at    TIMESTAMPTZ NOT NULL DEFAULT now(),
            PRIMARY KEY (simulation_id, metric)
        );
        """
    )


def downgrade() -> None:
    op.execute(
        """
        DROP TABLE benchmarks_v2.s2s_results;
        DROP TABLE benchmarks_v2.s2s_fetch_queue;
        """
    )
