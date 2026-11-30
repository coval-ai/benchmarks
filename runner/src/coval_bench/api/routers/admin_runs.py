# Copyright 2026 The Coval Benchmarks Authors
# SPDX-License-Identifier: Apache-2.0

"""Admin endpoint that starts one S2S run: one model on one test set.

Coval-org only (``require_coval_admin``). The run happens on the private Corral job;
this route only checks the request against the registry and the scenario map and
starts it. Every started run spends provider credits.
"""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from typing import Any

import structlog
from fastapi import APIRouter, Depends, HTTPException, Response
from google.api_core.exceptions import GoogleAPIError
from google.auth.exceptions import GoogleAuthError
from psycopg_pool import AsyncConnectionPool
from pydantic import BaseModel, ConfigDict, Field

from coval_bench.api.clerk import CovalAdmin
from coval_bench.api.deps import get_pool, get_settings, require_coval_admin
from coval_bench.api.internal import never_shared
from coval_bench.config import Settings
from coval_bench.db.registry_store import RegistryStore
from coval_bench.registries import Benchmark
from coval_bench.registries.models import Architecture, Orchestration
from coval_bench.s2s.corral_start import (
    CorralStartError,
    corral_args,
    corral_models,
    running_execution,
    start_corral,
)
from coval_bench.s2s.run_plan import JUDGE, RunPlan, run_plan
from coval_bench.s2s.scenario_map import read_scenario_map

logger = structlog.get_logger("coval_bench.api.admin_runs")

router = APIRouter(tags=["admin"], dependencies=[Depends(require_coval_admin)])

_START_TIMEOUT_S = 15.0
_MAP_TIMEOUT_S = 10.0


class AdminRunCreate(BaseModel):
    """One run to start. A list left out means everything the test set lists."""

    model_config = ConfigDict(extra="forbid")

    model_id: int
    test_set: str = Field(min_length=1)
    personas: list[str] | None = Field(default=None, min_length=1)
    metrics: list[str] | None = Field(default=None, min_length=1)
    test_cases: list[str] | None = Field(default=None, min_length=1)
    force: bool = False


class AdminRunOut(BaseModel):
    """The run that was started. ``test_cases`` is null when the test set's own apply."""

    execution: str
    model: str
    test_set: str
    personas: list[str]
    metrics: list[str]
    test_cases: list[str] | None
    started_by: str | None


def _known(noun: str, asked: Sequence[str] | None, listed: Sequence[str], test_set: str) -> None:
    if asked is not None and len(set(asked)) != len(asked):
        raise HTTPException(422, f"a {noun} is named more than once")
    missing = [name for name in asked or () if name not in listed]
    if missing:
        have = ", ".join(listed) or "none"
        raise HTTPException(422, f"{test_set} has no {noun} {', '.join(missing)}; it has {have}")


def _corral_model(plan: RunPlan, provider: str, model: str) -> tuple[str, str | None]:
    """The name Corral runs the model under, and whose prompt it borrows when it has none."""
    own = plan.agent_for(provider, model)
    if own is not None:
        return own, None
    name = f"{provider}/{model}"
    if name in plan.agents:
        raise HTTPException(422, f"{name} is another model's agent on {plan.test_set}")
    if plan.has_prompt_file:
        return name, None
    if plan.prompt_holder is None:
        raise HTTPException(422, f"{name} has no agent on {plan.test_set} to take its prompt from")
    return name, plan.prompt_holder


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


async def _refuse_a_second_run(job: str, model: str, test_set: str) -> None:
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


@router.post("/admin/runs", response_model=AdminRunOut, status_code=202)
async def start_admin_run(
    body: AdminRunCreate,
    response: Response,
    admin: CovalAdmin = Depends(require_coval_admin),
    pool: AsyncConnectionPool[Any] = Depends(get_pool),
    settings: Settings = Depends(get_settings),
) -> AdminRunOut:
    """Start one S2S model on one test set, on the personas, metrics and cases named."""
    never_shared(response)
    job = settings.corral_job.strip()
    if not job or not settings.s2s_scenario_map_uri.strip():
        raise HTTPException(503, "starting runs is not set up")
    record = await RegistryStore(pool).get_model(body.model_id)
    if record is None or record.modality is not Benchmark.S2S:
        raise HTTPException(404, "no such S2S model")
    if (
        record.architecture is not Architecture.SPEECH_TO_SPEECH
        or record.orchestration is Orchestration.PLATFORM
    ):
        raise HTTPException(422, "only a speech-to-speech model on the harness can be started")
    plan = await _plan(body.test_set, settings)
    _known("persona", body.personas, plan.personas, plan.test_set)
    _known("metric", body.metrics, plan.metrics, plan.test_set)
    _known("test case", body.test_cases, plan.test_cases, plan.test_set)
    if body.metrics is not None and JUDGE in plan.metrics and JUDGE not in body.metrics:
        raise HTTPException(422, f"{plan.test_set} runs are only stored with its {JUDGE} metric")
    model, prompt_from = _corral_model(plan, record.provider, record.model)
    if not body.force:
        catalog = await asyncio.to_thread(corral_models)
        if catalog is not None and model not in catalog:
            raise HTTPException(
                404, f"Corral's catalog has no {model}; pass force to start it anyway"
            )
        await _refuse_a_second_run(job, model, plan.test_set)
    args = corral_args(
        model=model,
        test_set=plan.test_set,
        personas=body.personas,
        metrics=body.metrics,
        test_cases=body.test_cases,
        prompt_from=prompt_from,
    )
    try:
        execution = await asyncio.wait_for(
            asyncio.to_thread(start_corral, job, args), timeout=_START_TIMEOUT_S
        )
    except TimeoutError as exc:
        raise HTTPException(
            502, "signing in to Cloud Run took too long; nothing was started"
        ) from exc
    except CorralStartError as exc:
        raise HTTPException(502, str(exc)) from exc
    logger.info(
        "admin_run_started",
        user_id=admin.user_id,
        model_id=record.id,
        test_set=plan.test_set,
        execution=execution,
    )
    return AdminRunOut(
        execution=execution,
        model=model,
        test_set=plan.test_set,
        personas=body.personas or list(plan.personas),
        metrics=body.metrics or list(plan.metrics),
        test_cases=body.test_cases,
        started_by=admin.email,
    )
