# Copyright 2026 The Coval Benchmarks Authors
# SPDX-License-Identifier: Apache-2.0

"""Let a partner-level metric be shared with named companies.

Revision ID: 20261130_0074
Revises:     20261130_0073
Create Date: 2026-11-30

``shared_with`` holds company slugs and matters only at the partner level. Null
means every partner, which is what the level meant before; an empty list means
no partner.
"""

from __future__ import annotations

from alembic import op

revision = "20261130_0074"
down_revision = "20261130_0073"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("SET LOCAL lock_timeout = '10s'")
    op.execute("ALTER TABLE benchmarks_v2.metrics ADD COLUMN shared_with TEXT[]")


def downgrade() -> None:
    op.execute("SET LOCAL lock_timeout = '10s'")
    op.execute("ALTER TABLE benchmarks_v2.metrics DROP COLUMN shared_with")
