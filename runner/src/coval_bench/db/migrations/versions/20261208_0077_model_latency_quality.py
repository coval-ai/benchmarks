# Copyright 2026 The Coval Benchmarks Authors
# SPDX-License-Identifier: Apache-2.0

"""Give each model a latency switch and a quality switch.

Revision ID: 20261208_0077
Revises:     20261208_0076
Create Date: 2026-12-08

``latency`` puts a model in the latency probe and ``quality`` in the quality sweeps.
Both start as whatever ``collected`` was, so every model runs exactly what it ran before.

``collected`` stays as a generated column, true when either switch is on, so everything
that reads it keeps working. Nothing can write it any more.
"""

from __future__ import annotations

from alembic import op

revision = "20261208_0077"
down_revision = "20261208_0076"
branch_labels = None
depends_on = None


def upgrade() -> None:
    """Add the switches, fill them from ``collected``, and make ``collected`` follow them."""
    op.execute("SET LOCAL lock_timeout = '10s'")
    op.execute(
        """
        ALTER TABLE benchmarks_v2.models
            ADD COLUMN latency BOOLEAN NOT NULL DEFAULT true,
            ADD COLUMN quality BOOLEAN NOT NULL DEFAULT true;
        UPDATE benchmarks_v2.models SET latency = collected, quality = collected;
        ALTER TABLE benchmarks_v2.models DROP COLUMN collected;
        ALTER TABLE benchmarks_v2.models
            ADD COLUMN collected BOOLEAN GENERATED ALWAYS AS (latency OR quality) STORED;
        """
    )


def downgrade() -> None:
    """Put ``collected`` back as a plain column, on when either switch was."""
    op.execute("SET LOCAL lock_timeout = '10s'")
    op.execute(
        """
        ALTER TABLE benchmarks_v2.models DROP COLUMN collected;
        ALTER TABLE benchmarks_v2.models ADD COLUMN collected BOOLEAN NOT NULL DEFAULT true;
        UPDATE benchmarks_v2.models SET collected = latency OR quality;
        ALTER TABLE benchmarks_v2.models ALTER COLUMN collected DROP DEFAULT;
        ALTER TABLE benchmarks_v2.models DROP COLUMN latency, DROP COLUMN quality;
        """
    )
