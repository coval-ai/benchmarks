# Copyright 2026 The Coval Benchmarks Authors
# SPDX-License-Identifier: Apache-2.0

"""Make the models ``collected`` column a switch of its own again.

Revision ID: 20261209_0079
Revises:     20261208_0078
Create Date: 2026-12-09

``collected`` is whether a model runs at all, for every benchmark. ``latency`` and
``quality`` say which parts of an STT or TTS model run while it does. Every row keeps
the value it had.
"""

from __future__ import annotations

from alembic import op

revision = "20261209_0079"
down_revision = "20261208_0078"
branch_labels = None
depends_on = None


def upgrade() -> None:
    """Stop generating ``collected`` and keep its values."""
    op.execute("SET LOCAL lock_timeout = '10s'")
    op.execute(
        """
        ALTER TABLE benchmarks_v2.models
            ALTER COLUMN collected DROP EXPRESSION,
            ALTER COLUMN collected SET DEFAULT true,
            ALTER COLUMN collected SET NOT NULL
        """
    )


def downgrade() -> None:
    """Generate ``collected`` from the two switches, turning both off where it was off."""
    op.execute("SET LOCAL lock_timeout = '10s'")
    op.execute(
        """
        UPDATE benchmarks_v2.models SET latency = false, quality = false WHERE NOT collected;
        ALTER TABLE benchmarks_v2.models DROP COLUMN collected;
        ALTER TABLE benchmarks_v2.models
            ADD COLUMN collected BOOLEAN GENERATED ALWAYS AS (latency OR quality) STORED;
        """
    )
