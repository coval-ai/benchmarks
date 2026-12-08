# Copyright 2026 The Coval Benchmarks Authors
# SPDX-License-Identifier: Apache-2.0

"""The S2S fetch queue: simulations Corral started that we haven't got scores for yet."""

from __future__ import annotations

from typing import Any

from psycopg_pool import AsyncConnectionPool
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field


class Simulation(BaseModel):
    """One simulation Corral started on Coval."""

    model_config = ConfigDict(extra="forbid")

    simulation_id: str = Field(min_length=1)
    provider: str = Field(min_length=1)
    model: str = Field(min_length=1)
    test_set: str = Field(min_length=1)
    test_case: str = Field(min_length=1)
    persona: str = Field(min_length=1)
    started_at: AwareDatetime


async def enqueue(pool: AsyncConnectionPool[Any], simulation: Simulation) -> None:
    """Queue *simulation* for fetching; one already queued is left as it is."""
    async with pool.connection() as conn:
        await conn.execute(
            """
            INSERT INTO benchmarks_v2.s2s_fetch_queue
                (simulation_id, provider, model, test_set, test_case, persona, started_at)
            VALUES (%s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (simulation_id) DO NOTHING
            """,
            (
                simulation.simulation_id,
                simulation.provider,
                simulation.model,
                simulation.test_set,
                simulation.test_case,
                simulation.persona,
                simulation.started_at,
            ),
        )
