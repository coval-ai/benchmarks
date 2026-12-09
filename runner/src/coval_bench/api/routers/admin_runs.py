# Copyright 2026 The Coval Benchmarks Authors
# SPDX-License-Identifier: Apache-2.0

"""Admin endpoint that starts one S2S run: one model on one test set.

Coval-org only (``require_coval_admin``). The run happens on the private Corral job;
this route only checks the request against the registry and the scenario map and
starts it. Every started run spends provider credits.
"""

from __future__ import annotations

import asyncio
from typing import Any

import psycopg
import structlog
from fastapi import APIRouter, Depends, HTTPException, Response
from google.api_core.exceptions import GoogleAPIError
from google.auth.exceptions import GoogleAuthError
from psycopg_pool import AsyncConnectionPool
from pydantic import BaseModel, ConfigDict, Field, model_validator

from coval_bench.api.clerk import CovalAdmin
from coval_bench.api.deps import get_pool, get_settings, require_coval_admin
from coval_bench.api.internal import never_shared
from coval_bench.config import Settings
from coval_bench.db.metric_store import MetricStore
from coval_bench.db.registry_store import ModelRecord, RegistryStore
from coval_bench.registries import Benchmark
from coval_bench.s2s.corral_start import (
    CorralStartError,
    runnable_models,
    running_execution,
    start_corral,
)
from coval_bench.s2s.run_plan import RunPlan, run_plan
from coval_bench.s2s.run_start import CannotStart, check_model, run_start
from coval_bench.s2s.scenario_map import read_scenario_map

logger = structlog.get_logger("coval_bench.api.admin_runs")

router = APIRouter(tags=["admin"], dependencies=[Depends(require_coval_admin)])

_START_TIMEOUT_S = 15.0
_MAP_TIMEOUT_S = 10.0


class AdminRunCreate(BaseModel):
    """One run to start. A list left out means everything the test set lists.

    The model is named by ``model_id`` or by ``model`` as ``provider/name``, never both.
    ``sample`` is how many test cases to run; left out runs them all.
    """

    model_config = ConfigDict(extra="forbid")

    model_id: int | None = None
    model: str | None = Field(default=None, pattern=r"^[^/\s]+/[^/\s]+$")
    test_set: str = Field(min_length=1)
    personas: list[str] | None = Field(default=None, min_length=1)
    metrics: list[str] | None = Field(default=None, min_length=1)
    sample: int | None = Field(default=None, ge=1)
    force: bool = False

    @model_validator(mode="after")
    def _one_model(self) -> AdminRunCreate:
        if (self.model_id is None) == (self.model is None):
            raise ValueError("give model or model_id, not both")
        return self


class AdminRunOut(BaseModel):
    """The run that was started."""

    execution: str
    model: str
    test_set: str
    personas: list[str]
    metrics: list[str]
    started_by: str | None


async def _plan(test_set: str, settings: Settings) -> RunPlan:
    try:
        raw = await asyncio.wait_for(
            asyncio.to_thread(read_scenario_map, settings.s2s_scenario_map_uri.strip()),
            timeout=_MAP_TIMEOUT_S,
        )
        plan = run_plan(raw, test_set)
    except (ValueError, RuntimeError, OSError, GoogleAPIError, GoogleAuthError) as exc:
        logger.warning("admin_run_scenario_map_unavailable", error=type(exc).__name__)
        raise HTTPException(503, "the scenario map is unavailable") from exc
    if plan is None:
        raise HTTPException(404, "no such test set")
    return plan


async def _block_duplicate(job: str, model: str, test_set: str) -> None:
    """409 while the same model is still running on the same test set; ``force`` skips this."""
    try:
        running = await asyncio.wait_for(
            asyncio.to_thread(running_execution, job, model, test_set), timeout=_START_TIMEOUT_S
        )
    except (TimeoutError, CorralStartError) as exc:
        raise HTTPException(
            502, "could not check whether this run is already going; pass force to start anyway"
        ) from exc
    if running is not None:
        raise HTTPException(
            409,
            f"{model} is already running on {test_set} as {running}; pass force to start another",
        )


async def _model(body: AdminRunCreate, store: RegistryStore) -> ModelRecord | None:
    """The row the request names, by id or by its S2S ``provider/name``."""
    if body.model_id is not None:
        return await store.get_model(body.model_id)
    for record in await store.list_models():
        if record.modality is Benchmark.S2S and f"{record.provider}/{record.model}" == body.model:
            return record
    return None


@router.post("/admin/runs", response_model=AdminRunOut, status_code=202)
async def start_admin_run(
    body: AdminRunCreate,
    response: Response,
    admin: CovalAdmin = Depends(require_coval_admin),
    pool: AsyncConnectionPool[Any] = Depends(get_pool),
    settings: Settings = Depends(get_settings),
) -> AdminRunOut:
    """Start one S2S model on one test set, on the personas and metrics named."""
    never_shared(response)
    job = settings.corral_job.strip()
    if not job or not settings.s2s_scenario_map_uri.strip():
        raise HTTPException(503, "starting runs is not set up")
    record = await _model(body, RegistryStore(pool))
    if record is None or record.modality is not Benchmark.S2S:
        raise HTTPException(404, "no such S2S model")
    try:
        check_model(record)
        plan = await _plan(body.test_set, settings)
        try:
            collected = frozenset(m.code for m in await MetricStore(pool).metrics() if m.collected)
        except psycopg.Error as exc:
            raise HTTPException(503, "metrics are unavailable") from exc
        start = run_start(
            record,
            plan,
            personas=body.personas,
            metrics=body.metrics,
            collected=collected,
            sample=body.sample,
        )
    except CannotStart as exc:
        raise HTTPException(422, str(exc)) from exc
    if not body.force:
        catalog = await asyncio.to_thread(runnable_models, settings.listed_models_uri.strip())
        if catalog is not None and start.model not in catalog:
            raise HTTPException(
                404, f"Corral's catalog has no {start.model}; pass force to start it anyway"
            )
        await _block_duplicate(job, start.model, start.test_set)
    try:
        execution = await asyncio.wait_for(
            asyncio.to_thread(start_corral, job, list(start.args)), timeout=_START_TIMEOUT_S
        )
    except TimeoutError as exc:
        raise HTTPException(
            502, "Cloud Run did not answer in time; the run may have started"
        ) from exc
    except CorralStartError as exc:
        raise HTTPException(502, str(exc)) from exc
    logger.info(
        "admin_run_started",
        user_id=admin.user_id,
        model_id=record.id,
        test_set=start.test_set,
        execution=execution,
    )
    return AdminRunOut(
        execution=execution,
        model=start.model,
        test_set=start.test_set,
        personas=list(start.personas),
        metrics=list(start.metrics),
        started_by=admin.email,
    )
