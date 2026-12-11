# Copyright 2026 The Coval Benchmarks Authors
# SPDX-License-Identifier: Apache-2.0
"""Seed the STT_TTS_CER metric that quality sweeps score on transcripts.

Revision ID: 20261211_0080
Revises:     20261209_0079
Create Date: 2026-12-11

``CharacterErrorRate`` stays the S2S metric.
"""

from __future__ import annotations

from alembic import op

revision = "20261211_0080"
down_revision = "20261209_0079"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute(
        """INSERT INTO benchmarks_v2.metrics (code, display_name)
           VALUES ('STT_TTS_CER', 'STT/TTS Character Error Rate')
           ON CONFLICT (code) DO NOTHING"""
    )


def downgrade() -> None:
    pass
