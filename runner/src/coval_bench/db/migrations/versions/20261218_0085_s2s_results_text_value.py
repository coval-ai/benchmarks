# Copyright 2026 The Coval Benchmarks Authors
# SPDX-License-Identifier: Apache-2.0
"""Let an S2S result hold a word in place of a number.

Revision ID: 20261218_0085
Revises:     20261218_0084
Create Date: 2026-12-18

Coval's End Reason metric answers with a word such as ``SCRIPT_DIVERGED``. A row
holds a number or a word, never both and never neither. Seeds the EndReason metric.
"""

from __future__ import annotations

from alembic import op

revision = "20261218_0085"
down_revision = "20261218_0084"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("SET LOCAL lock_timeout = '10s'")
    op.execute(
        """
        ALTER TABLE benchmarks_v2.s2s_results
            ADD COLUMN text_value TEXT CHECK (text_value <> ''),
            ALTER COLUMN value DROP NOT NULL,
            ADD CONSTRAINT s2s_results_one_value
                CHECK ((value IS NULL) <> (text_value IS NULL));
        """
    )
    op.execute(
        """INSERT INTO benchmarks_v2.metrics (code, display_name)
           VALUES ('EndReason', 'End Reason')
           ON CONFLICT (code) DO NOTHING"""
    )


def downgrade() -> None:
    """Drop the rows that hold a word: they have no number to go back to."""
    op.execute("SET LOCAL lock_timeout = '10s'")
    op.execute(
        """
        DELETE FROM benchmarks_v2.s2s_results WHERE value IS NULL;
        ALTER TABLE benchmarks_v2.s2s_results
            DROP CONSTRAINT s2s_results_one_value,
            DROP COLUMN text_value,
            ALTER COLUMN value SET NOT NULL;
        """
    )
