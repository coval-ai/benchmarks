# Copyright 2026 The Coval Benchmarks Authors
# SPDX-License-Identifier: Apache-2.0
"""Seed the two scores of a task-based test set.

Revision ID: 20261229_0085
Revises:     20261218_0084
Create Date: 2026-12-29
"""

from __future__ import annotations

from alembic import op

revision = "20261229_0085"
down_revision = "20261218_0084"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute(
        """INSERT INTO benchmarks_v2.metrics (code, display_name)
           VALUES ('TaskCompleted', 'Task Completed'),
                  ('TaskSpokenBehavior', 'Task Spoken Behavior')
           ON CONFLICT (code) DO NOTHING"""
    )


def downgrade() -> None:
    pass
