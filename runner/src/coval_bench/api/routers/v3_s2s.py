# Copyright 2026 The Coval Benchmarks Authors
# SPDX-License-Identifier: Apache-2.0

"""Corral posts each simulation it starts here, and the scores we fetch later are read here."""

from __future__ import annotations

from typing import Any

import psycopg
from fastapi import APIRouter, Depends, HTTPException, Query
from psycopg_pool import AsyncConnectionPool
from starlette.requests import Request

from coval_bench.api.deps import get_pool
from coval_bench.api.ratelimit import limiter
from coval_bench.api.schemas import ErrorResponse, S2SResultOut, S2SResultsResponse
from coval_bench.api.v3_access import coval_only
from coval_bench.db.s2s_store import Simulation, enqueue, results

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


@router.get(
    "/s2s/results", response_model=S2SResultsResponse, responses={400: {"model": ErrorResponse}}
)
@limiter.limit("60/minute")
async def list_results(
    request: Request,  # required by slowapi
    model: str | None = Query(default=None),
    test_set: str | None = Query(default=None),
    limit: int = Query(default=100, ge=1, le=1000),
    pool: AsyncConnectionPool[Any] = Depends(get_pool),
) -> S2SResultsResponse:
    """The newest fetched scores, one row per simulation and metric. ``limit`` counts rows."""
    try:
        rows = await results(pool, model=model, test_set=test_set, limit=limit)
    except psycopg.Error as exc:
        raise HTTPException(503, "s2s results are unavailable") from exc
    return S2SResultsResponse(results=[S2SResultOut(**row.model_dump()) for row in rows])
