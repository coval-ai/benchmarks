# Copyright 2026 The Coval Benchmarks Authors
# SPDX-License-Identifier: Apache-2.0

"""Give probe results the two parts of TTFA.

Revision ID: 20261130_0073
Revises:     20261124_0072
Create Date: 2026-11-30

A TTS probe's TTFA is silence at the start of the audio plus the network
roundtrip, both in milliseconds. The probe writes the leading silence and the
roundtrip is the rest, kept by the database. Both are null when the probe didn't
measure the silence, and for STT.
"""

from __future__ import annotations

from alembic import op

revision = "20261130_0073"
down_revision = "20261124_0072"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute(
        """
        ALTER TABLE benchmarks_v2.probe_results
            ADD COLUMN ttfa_leading_silence_ms DOUBLE PRECISION
            CHECK (
                ttfa_leading_silence_ms >= 0
                AND ttfa_leading_silence_ms NOT IN ('NaN'::float8, 'Infinity'::float8)
            ),
            ADD COLUMN ttfa_roundtrip_ms DOUBLE PRECISION
            GENERATED ALWAYS AS (ttfa_ms - ttfa_leading_silence_ms) STORED;
        """
    )


def downgrade() -> None:
    op.execute(
        """
        ALTER TABLE benchmarks_v2.probe_results
            DROP COLUMN ttfa_roundtrip_ms,
            DROP COLUMN ttfa_leading_silence_ms;
        """
    )
