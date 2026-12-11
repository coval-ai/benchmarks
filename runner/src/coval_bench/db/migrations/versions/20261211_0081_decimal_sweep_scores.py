# Copyright 2026 The Coval Benchmarks Authors
# SPDX-License-Identifier: Apache-2.0
"""Let a sweep score's error count be a decimal.

Revision ID: 20261211_0081
Revises:     20261211_0080
Create Date: 2026-12-11

A weighted error count isn't a whole number. Reference units stay whole.
"""

from __future__ import annotations

from alembic import op

revision = "20261211_0081"
down_revision = "20261211_0080"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("SET LOCAL lock_timeout = '10s'")
    op.execute("ALTER TABLE benchmarks_v2.sweep_scores ALTER COLUMN errors TYPE NUMERIC")


def downgrade() -> None:
    op.execute("SET LOCAL lock_timeout = '10s'")
    op.execute(
        "ALTER TABLE benchmarks_v2.sweep_scores"
        " ALTER COLUMN errors TYPE INTEGER USING round(errors)::integer"
    )
