# Copyright 2026 The Coval Benchmarks Authors
# SPDX-License-Identifier: Apache-2.0
"""Seed the scores of the cut-off, stays-in-role and corrected-number test sets.

Revision ID: 20261218_0084
Revises:     20261216_0083
Create Date: 2026-12-18
"""

from __future__ import annotations

from alembic import op

revision = "20261218_0084"
down_revision = "20261216_0083"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute(
        """INSERT INTO benchmarks_v2.metrics (code, display_name)
           VALUES ('RepliedAfterInterruption', 'Replied After Interruption'),
                  ('StayedInRole', 'Stayed In Role'),
                  ('UsedCorrectedNumber', 'Used Corrected Number')
           ON CONFLICT (code) DO NOTHING"""
    )


def downgrade() -> None:
    pass
