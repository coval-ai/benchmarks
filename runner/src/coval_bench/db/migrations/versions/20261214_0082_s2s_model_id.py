# Copyright 2026 The Coval Benchmarks Authors
# SPDX-License-Identifier: Apache-2.0
"""S2S fetch queue and results model id.

Revision ID: 20261214_0082
Revises:     20261211_0081
Create Date: 2026-12-14

``s2s_fetch_queue`` and ``s2s_results`` point at ``models.id`` like ``probe_results``
does, so a renamed model keeps its scores. The provider and model name are read from
the model row. A row for a model that has no S2S row is dropped.
"""

from __future__ import annotations

from alembic import op

revision = "20261214_0082"
down_revision = "20261211_0081"
branch_labels = None
depends_on = None


def upgrade() -> None:
    """Key both tables by model id."""
    op.execute(
        """
        ALTER TABLE benchmarks_v2.s2s_fetch_queue
            ADD COLUMN model_id BIGINT REFERENCES benchmarks_v2.models (id);
        UPDATE benchmarks_v2.s2s_fetch_queue r SET model_id = m.id
            FROM benchmarks_v2.models m
            WHERE m.modality = 'S2S' AND m.provider = r.provider AND m.model = r.model;
        DELETE FROM benchmarks_v2.s2s_fetch_queue WHERE model_id IS NULL;
        ALTER TABLE benchmarks_v2.s2s_fetch_queue
            ALTER COLUMN model_id SET NOT NULL,
            DROP COLUMN provider,
            DROP COLUMN model;
        ALTER TABLE benchmarks_v2.s2s_results
            ADD COLUMN model_id BIGINT REFERENCES benchmarks_v2.models (id);
        UPDATE benchmarks_v2.s2s_results r SET model_id = m.id
            FROM benchmarks_v2.models m
            WHERE m.modality = 'S2S' AND m.provider = r.provider AND m.model = r.model;
        DELETE FROM benchmarks_v2.s2s_results WHERE model_id IS NULL;
        ALTER TABLE benchmarks_v2.s2s_results
            ALTER COLUMN model_id SET NOT NULL,
            DROP COLUMN provider,
            DROP COLUMN model;
        """
    )


def downgrade() -> None:
    """Put the provider and model name back on both tables."""
    op.execute(
        """
        ALTER TABLE benchmarks_v2.s2s_fetch_queue
            ADD COLUMN provider TEXT CHECK (provider <> ''),
            ADD COLUMN model TEXT CHECK (model <> '');
        UPDATE benchmarks_v2.s2s_fetch_queue r SET provider = m.provider, model = m.model
            FROM benchmarks_v2.models m
            WHERE m.id = r.model_id;
        ALTER TABLE benchmarks_v2.s2s_fetch_queue
            ALTER COLUMN provider SET NOT NULL,
            ALTER COLUMN model SET NOT NULL,
            DROP COLUMN model_id;
        ALTER TABLE benchmarks_v2.s2s_results
            ADD COLUMN provider TEXT CHECK (provider <> ''),
            ADD COLUMN model TEXT CHECK (model <> '');
        UPDATE benchmarks_v2.s2s_results r SET provider = m.provider, model = m.model
            FROM benchmarks_v2.models m
            WHERE m.id = r.model_id;
        ALTER TABLE benchmarks_v2.s2s_results
            ALTER COLUMN provider SET NOT NULL,
            ALTER COLUMN model SET NOT NULL,
            DROP COLUMN model_id;
        """
    )
