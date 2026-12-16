# Copyright 2026 The Coval Benchmarks Authors
# SPDX-License-Identifier: Apache-2.0
"""Seed the CorralTurnLatency metric: Corral's own timer, next to V2V from Coval's recording.

Revision ID: 20261216_0083
Revises:     20261214_0082
Create Date: 2026-12-16
"""

from __future__ import annotations

from alembic import op

revision = "20261216_0083"
down_revision = "20261214_0082"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute(
        """INSERT INTO benchmarks_v2.metrics (code, display_name)
           VALUES ('CorralTurnLatency', 'Corral Turn Latency')
           ON CONFLICT (code) DO NOTHING"""
    )


def downgrade() -> None:
    pass
