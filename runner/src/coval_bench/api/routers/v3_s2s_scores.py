# Copyright 2026 The Coval Benchmarks Authors
# SPDX-License-Identifier: Apache-2.0

"""GET /v3/s2s/scores: each model's S2S scores over a time range, from the fetched calls."""

from __future__ import annotations

import asyncio
from collections import defaultdict
from datetime import UTC, datetime
from typing import Any, Literal

import psycopg
from cachetools import TTLCache
from fastapi import APIRouter, Depends, HTTPException, Query
from psycopg_pool import AsyncConnectionPool
from starlette.requests import Request

from coval_bench.api.cache import get_or_fill
from coval_bench.api.common import WINDOW_DURATIONS
from coval_bench.api.deps import get_cache, get_cache_locks, get_pool
from coval_bench.api.ratelimit import limiter
from coval_bench.api.schemas import ErrorResponse, S2SScoreOut, S2SScoresResponse
from coval_bench.api.v3_access import Sees, visible
from coval_bench.db.s2s_store import fetch_scores
from coval_bench.registries import METRIC_SPECS, Metric

router = APIRouter(tags=["s2s"])

WindowLiteral = Literal["7d", "30d"]
_STATS = ("mean", "min", "p25", "p50", "p75", "p90", "p95", "max")


@router.get(
    "/s2s/scores", response_model=S2SScoresResponse, responses={400: {"model": ErrorResponse}}
)
@limiter.limit("60/minute")
async def get_scores(
    request: Request,  # required by slowapi
    window: WindowLiteral = Query(default="7d"),
    benchmark: str | None = Query(default=None),
    metric: str | None = Query(default=None),
    model_id: int | None = Query(default=None),
    breakdown: Literal["condition"] | None = Query(default=None),
    pool: AsyncConnectionPool[Any] = Depends(get_pool),
    sees: Sees = Depends(visible),
    cache: TTLCache[Any, Any] = Depends(get_cache),
    cache_locks: defaultdict[Any, asyncio.Lock] = Depends(get_cache_locks),
) -> S2SScoresResponse:
    """One row per model, benchmark and metric: stats over the window's calls, every
    caller condition together.

    ``breakdown=condition`` returns one row per condition instead, each naming its
    ``condition``; a response never holds both levels. A benchmark is a test set without
    its version, which is ``benchmark_version``. A call counts toward a metric only if it
    has a score for it, so ``sample_count`` differs between a model's metrics.
    ``InterruptionYielded`` and ``BackchannelContinued`` count only the calls where the
    interruption cue landed. A call counts once its scores have all been fetched. The
    rows are cached for every caller; what each caller may see is decided after.
    """

    async def fill() -> list[dict[str, Any]]:
        return await fetch_scores(pool, since=datetime.now(UTC) - WINDOW_DURATIONS[window])

    try:
        rows, _ = await get_or_fill(cache, cache_locks, ("v3-s2s-scores", window), fill)
    except psycopg.Error as exc:
        raise HTTPException(503, "s2s scores are unavailable") from exc

    scores = [
        S2SScoreOut(
            model_id=row["model_id"],
            provider=row["provider"],
            model=row["model"],
            benchmark=row["benchmark"],
            benchmark_version=row["benchmark_version"],
            condition=row["condition"],
            metric=row["metric"],
            unit=METRIC_SPECS[Metric(row["metric"])].units,
            stddev=None if row["stddev"] is None else round(row["stddev"], 2),
            sample_count=row["sample_count"],
            **{stat: round(row[stat], 2) for stat in _STATS},
        )
        for row in rows
        if (row["condition"] is None) == (breakdown is None)
        and sees(row["model_id"], row["metric"], benchmark=row["benchmark_visibility"])
        and benchmark in (None, row["benchmark"])
        and metric in (None, row["metric"])
        and model_id in (None, row["model_id"])
    ]
    return S2SScoresResponse(scores=scores)
