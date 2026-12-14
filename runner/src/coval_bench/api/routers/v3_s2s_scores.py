# Copyright 2026 The Coval Benchmarks Authors
# SPDX-License-Identifier: Apache-2.0

"""GET /v3/s2s/scores and its points: each model's S2S scores over a time range, from the
fetched calls."""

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
from coval_bench.api.schemas import (
    ErrorResponse,
    S2SScoreOut,
    S2SScorePointOut,
    S2SScorePointsResponse,
    S2SScoresResponse,
)
from coval_bench.api.v3_access import Sees, visible
from coval_bench.db.s2s_store import fetch_score_points, fetch_scores
from coval_bench.registries import METRIC_SPECS, Metric

router = APIRouter(tags=["s2s"])

WindowLiteral = Literal["7d", "30d"]
StatisticLiteral = Literal["mean", "p50", "p90", "p95", "max"]
_FRACTIONS: dict[str, float | None] = {
    "mean": None,
    "p50": 0.5,
    "p90": 0.9,
    "p95": 0.95,
    "max": 1.0,
}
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


@router.get(
    "/s2s/scores/points",
    response_model=S2SScorePointsResponse,
    responses={400: {"model": ErrorResponse}},
)
@limiter.limit("60/minute")
async def get_score_points(
    request: Request,  # required by slowapi
    benchmark: str = Query(...),
    metric: Metric = Query(...),
    window: WindowLiteral = Query(default="7d"),
    statistic: StatisticLiteral = Query(default="mean"),
    pool: AsyncConnectionPool[Any] = Depends(get_pool),
    sees: Sees = Depends(visible),
) -> S2SScorePointsResponse:
    """Every model's *metric* on *benchmark* over the window, as points for a chart.

    There is one point per model, benchmark version and UTC day, over that day's calls
    with every caller condition together. A point is the mean, or with ``statistic`` a
    percentile or the maximum. The calls that count are the ones
    ``/s2s/scores`` counts, and a day with none has no point. The window's first day is
    whole, so it starts at that day's UTC midnight.
    """
    first_day = (datetime.now(UTC) - WINDOW_DURATIONS[window]).replace(
        hour=0, minute=0, second=0, microsecond=0
    )
    try:
        rows = await fetch_score_points(
            pool,
            benchmark=benchmark,
            metric=metric.value,
            since=first_day,
            fraction=_FRACTIONS[statistic],
        )
    except psycopg.Error as exc:
        raise HTTPException(503, "s2s scores are unavailable") from exc

    points = [
        S2SScorePointOut(
            model_id=row["model_id"],
            provider=row["provider"],
            model=row["model"],
            benchmark_version=row["benchmark_version"],
            day=row["day"],
            value=round(row["value"], 2),
            sample_count=row["sample_count"],
        )
        for row in rows
        if sees(row["model_id"], metric.value, benchmark=row["benchmark_visibility"])
    ]
    return S2SScorePointsResponse(
        benchmark=benchmark,
        metric=metric.value,
        statistic=statistic,
        unit=METRIC_SPECS[metric].units,
        points=points,
    )
