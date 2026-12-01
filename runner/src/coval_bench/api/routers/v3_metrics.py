# Copyright 2026 The Coval Benchmarks Authors
# SPDX-License-Identifier: Apache-2.0

"""/v3/metrics: who sees each metric and whether it is collected. Coval staff write."""

from __future__ import annotations

from collections.abc import Awaitable
from typing import Any

import psycopg
import structlog
from fastapi import APIRouter, Depends, HTTPException
from psycopg_pool import AsyncConnectionPool
from starlette.requests import Request

from coval_bench.api.deps import get_pool, get_settings
from coval_bench.api.internal import _VISIBLE_TO
from coval_bench.api.ratelimit import limiter
from coval_bench.api.routers.admin_models import _start_sync
from coval_bench.api.schemas import ErrorResponse, MetricOut, MetricPatch, MetricsResponse
from coval_bench.api.v3_access import Caller, coval_only, viewer, writer
from coval_bench.config import Settings
from coval_bench.db.company_store import CompanyStore
from coval_bench.db.metric_store import MetricStore, RegisteredMetric
from coval_bench.registries import Benchmark, Metric
from coval_bench.registries.metrics import METRIC_SPECS, toggle_error
from coval_bench.s2s.scenario_map import DAILY_ANCHOR

router = APIRouter(tags=["metrics"])
logger = structlog.get_logger("coval_bench.api.v3_metrics")

_WRITE_ERRORS: dict[int | str, dict[str, Any]] = {
    code: {"model": ErrorResponse} for code in (400, 403, 404)
}


async def _guarded[T](call: Awaitable[T]) -> T:
    try:
        return await call
    except psycopg.Error as exc:
        raise HTTPException(503, "metrics are unavailable") from exc


def _out(metric: RegisteredMetric, who: Caller) -> MetricOut:
    out = MetricOut(
        code=metric.code, display_name=metric.display_name, visibility=metric.visibility
    )
    if who.level != "coval":
        return out
    out.collected = metric.collected
    out.shared_with = metric.shared_with
    if metric.code not in Metric:
        out.retired = True
        return out
    spec = METRIC_SPECS[Metric(metric.code)]
    parent = spec.component_of or spec.depends_on
    out.depends_on = parent.value if parent else None
    out.retired = spec.retired
    return out


@router.get("/metrics", response_model=MetricsResponse)
@limiter.limit("60/minute")
async def get_metrics(
    request: Request,  # required by slowapi
    pool: AsyncConnectionPool[Any] = Depends(get_pool),
    who: Caller = Depends(viewer),
) -> MetricsResponse:
    """Every metric the caller may see, in code order.

    The public sees public metrics, a partner org also sees the partner-level ones shared
    with it, and coval staff see every metric with whether it is collected.
    """
    metrics = await _guarded(MetricStore(pool).metrics())
    return MetricsResponse(
        metrics=[
            _out(m, who)
            for m in metrics
            if m.visibility in _VISIBLE_TO[who.level]
            and (
                who.level == "coval"
                or m.visibility != "partner"
                or m.shared_with is None
                or who.company in m.shared_with
            )
        ]
    )


@router.patch("/metrics/{code}", response_model=MetricOut, responses=_WRITE_ERRORS)
@limiter.limit("60/minute")
async def update(
    request: Request,  # required by slowapi
    code: str,
    body: MetricPatch,
    who: Caller = Depends(coval_only),
    pool: AsyncConnectionPool[Any] = Depends(get_pool),
    settings: Settings = Depends(get_settings),
) -> MetricOut:
    """Change who sees a metric, whether it is collected, or both. Coval staff only.

    ``visibility`` takes effect on the next request. ``shared_with`` names the companies a
    partner-level metric goes to: null is every partner, an empty list is none, and it
    is cleared when the metric leaves the partner level. A ``collected`` change is refused
    on a retired metric and on one turned on while the metric it depends on is off. A
    change to an S2S metric starts the S2S sync. The daily datasets' anchor metric cannot
    be turned off: the fetch writes nothing for a run without it.
    """
    org = writer(who)
    sharing = "shared_with" in body.model_fields_set
    if body.visibility is None and body.collected is None and not sharing:
        raise HTTPException(400, "give visibility, collected or shared_with")
    if body.collected is False and code == DAILY_ANCHOR.value:
        raise HTTPException(400, f"{code} anchors the daily S2S datasets and stays collected")
    current = {m.code: m for m in await _guarded(MetricStore(pool).metrics())}
    if code not in current:
        raise HTTPException(404, "no such metric")
    if body.collected is not None:
        refusal = toggle_error(
            code, body.collected, {m.code for m in current.values() if m.collected}
        )
        if refusal is not None:
            raise HTTPException(400, refusal)
    level = body.visibility or current[code].visibility
    shared_with = body.shared_with
    if shared_with is not None and level != "partner":
        raise HTTPException(400, "shared_with applies to a partner-level metric")
    if sharing and shared_with is not None:
        known = {company.slug for company in await _guarded(CompanyStore(pool).companies())}
        unknown = sorted(set(shared_with) - known)
        if unknown:
            raise HTTPException(400, f"not a company: {', '.join(unknown)}")
        shared_with = sorted(set(shared_with))
    changed = await _guarded(
        MetricStore(pool).update(
            code,
            visibility=body.visibility,
            collected=body.collected,
            shared_with=shared_with,
            set_shared_with=sharing,
        )
    )
    if changed is None:
        raise HTTPException(404, "no such metric")
    before, after = changed
    logger.info(
        "metric_changed",
        code=after.code,
        visibility=after.visibility,
        collected=after.collected,
        shared_with=after.shared_with,
        was_visibility=before.visibility,
        was_collected=before.collected,
        was_shared_with=before.shared_with,
        org=org,
    )
    scored_daily = (
        after.code in Metric and Benchmark.S2S in METRIC_SPECS[Metric(after.code)].benchmarks
    )
    if before.collected != after.collected and scored_daily and not await _start_sync(settings):
        logger.warning("metric_sync_not_started", code=after.code)
    return _out(after, who)
