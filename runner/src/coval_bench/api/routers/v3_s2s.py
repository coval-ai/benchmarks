# Copyright 2026 The Coval Benchmarks Authors
# SPDX-License-Identifier: Apache-2.0

"""Corral posts each simulation it starts here, so we fetch its scores later."""

from __future__ import annotations

from typing import Any

import psycopg
from fastapi import APIRouter, Depends, HTTPException
from psycopg_pool import AsyncConnectionPool

from coval_bench.api.deps import get_pool
from coval_bench.api.v3_access import coval_only
from coval_bench.db.s2s_store import Simulation, enqueue

router = APIRouter(tags=["s2s"], dependencies=[Depends(coval_only)])


@router.post("/s2s/simulations", status_code=204)
async def enqueue_simulation(
    body: Simulation,
    pool: AsyncConnectionPool[Any] = Depends(get_pool),
) -> None:
    """Queue one simulation for fetching. Sending one that's still queued does nothing."""
    try:
        await enqueue(pool, body)
    except psycopg.Error as exc:
        raise HTTPException(503, "the fetch queue is unavailable") from exc
