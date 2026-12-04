# Copyright 2026 The Coval Benchmarks Authors
# SPDX-License-Identifier: Apache-2.0

"""Index probe results on scheduled_at.

Revision ID: 20261204_0075
Revises:     20261130_0074
Create Date: 2026-12-04

The latency reads filter on ``scheduled_at`` across every model, and the only
index leads with ``model_id``.
"""

from __future__ import annotations

from alembic import op

revision = "20261204_0075"
down_revision = "20261130_0074"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("SET LOCAL lock_timeout = '10s'")
    op.execute(
        "CREATE INDEX probe_results_scheduled_at_idx ON benchmarks_v2.probe_results (scheduled_at)"
    )


def downgrade() -> None:
    op.execute("SET LOCAL lock_timeout = '10s'")
    op.execute("DROP INDEX benchmarks_v2.probe_results_scheduled_at_idx")
