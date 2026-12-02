# Copyright 2026 The Coval Benchmarks Authors
# SPDX-License-Identifier: Apache-2.0

"""Start the day's S2S runs: every collected model on each test set named."""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field

import click
import psycopg
import structlog
from google.api_core.exceptions import GoogleAPIError
from google.auth.exceptions import GoogleAuthError

from coval_bench.config import Settings, get_settings
from coval_bench.db.conn import lifespan_pool
from coval_bench.db.registry_store import ModelRecord, RegistryStore
from coval_bench.logging import configure_logging
from coval_bench.registries import Benchmark
from coval_bench.registries.models import Architecture, Orchestration
from coval_bench.s2s.corral_start import (
    CorralStartError,
    catalog_models,
    start_corral,
    unfinished_executions,
)
from coval_bench.s2s.run_plan import RunPlan, run_plan
from coval_bench.s2s.run_start import CannotStart, RunStart, run_start
from coval_bench.s2s.scenario_map import read_scenario_map

logger = structlog.get_logger("coval_bench.s2s.daily_start")

POLL_S = 30.0
LIST_TRIES = 5


@dataclass
class Started:
    """What one pass did, each entry naming its model and test set."""

    started: list[dict[str, str]] = field(default_factory=list)
    skipped: list[dict[str, str]] = field(default_factory=list)
    failed: list[dict[str, str]] = field(default_factory=list)
    stopped: str | None = None


def daily_models(records: Iterable[ModelRecord]) -> list[ModelRecord]:
    """The collected S2S models Corral runs natively, in a steady order."""
    return sorted(
        (
            record
            for record in records
            if record.modality is Benchmark.S2S
            and record.collected
            and record.architecture is Architecture.SPEECH_TO_SPEECH
            and record.orchestration is not Orchestration.PLATFORM
        ),
        key=lambda record: (record.provider, record.model),
    )


def planned_runs(
    models: Sequence[ModelRecord], plans: Sequence[RunPlan], catalog: frozenset[str] | None
) -> tuple[list[RunStart], list[dict[str, str]]]:
    """(runs to start, runs that cannot start with the reason), one per test set and model."""
    runs: list[RunStart] = []
    skipped: list[dict[str, str]] = []
    for plan in plans:
        for record in models:
            name = f"{record.provider}/{record.model}"
            try:
                run = run_start(record, plan)
            except CannotStart as exc:
                skipped.append({"model": name, "test_set": plan.test_set, "reason": str(exc)})
                continue
            if catalog is not None and run.model not in catalog:
                reason = f"Corral's catalog has no {run.model}"
                skipped.append({"model": run.model, "test_set": run.test_set, "reason": reason})
                continue
            runs.append(run)
    return runs, skipped


def _free_slot(job: str, run: RunStart, at_once: int, sleep: Callable[[float], None]) -> str | None:
    """Wait until fewer than ``at_once`` runs are going; the execution already running this one."""
    failures = 0
    while True:
        try:
            running = unfinished_executions(job)
        except CorralStartError:
            failures += 1
            if failures >= LIST_TRIES:
                raise
            sleep(POLL_S)
            continue
        failures = 0
        for name, model, test_set in running:
            if (model, test_set) == (run.model, run.test_set):
                return name
        if len(running) < at_once:
            return None
        sleep(POLL_S)


def start_runs(
    job: str,
    runs: Sequence[RunStart],
    at_once: int,
    sleep: Callable[[float], None] = time.sleep,
) -> Started:
    """Start each run on ``job``, at most ``at_once`` going at a time, counting every run on it."""
    done = Started()
    for run in runs:
        entry = {"model": run.model, "test_set": run.test_set}
        try:
            already = _free_slot(job, run, at_once, sleep)
        except CorralStartError as exc:
            done.stopped = str(exc)
            logger.error("s2s_daily_stopped", error=str(exc), **entry)
            break
        if already is not None:
            done.skipped.append({**entry, "reason": f"already running as {already}"})
            continue
        try:
            execution = start_corral(job, list(run.args))
        except CorralStartError as exc:
            done.failed.append({**entry, "reason": str(exc)})
            logger.error("s2s_daily_start_failed", error=str(exc), **entry)
            continue
        done.started.append({**entry, "execution": execution})
        logger.info("s2s_daily_started", execution=execution, **entry)
    return done


async def _collected(settings: Settings) -> list[ModelRecord]:
    async with lifespan_pool(settings) as pool:
        return daily_models(await RegistryStore(pool).list_models())


@click.command(name="start-s2s-daily")
@click.option(
    "--test-set",
    "test_sets",
    multiple=True,
    required=True,
    help="Scenario map test set to run, as name.version (repeatable).",
)
@click.option(
    "--at-once",
    default=2,
    show_default=True,
    type=click.IntRange(min=1),
    help="Runs going on the Corral job at a time, counting ones started elsewhere.",
)
@click.option(
    "--dry-run", is_flag=True, default=False, help="Print what would start; start nothing."
)
def start_s2s_daily(test_sets: tuple[str, ...], at_once: int, dry_run: bool) -> None:
    """Start every collected S2S model on each test set, on the Corral job.

    A run that cannot start, or is already going, is skipped and reported. Every run
    spends provider credits.
    """
    settings = get_settings()
    configure_logging(level=settings.log_level)
    job = settings.corral_job.strip()
    uri = settings.s2s_scenario_map_uri.strip()
    if not job or not uri:
        raise click.ClickException("CORRAL_JOB and S2S_SCENARIO_MAP_URI must both be set")
    try:
        raw = read_scenario_map(uri)
        plans: list[RunPlan] = []
        for name in dict.fromkeys(test_sets):
            plan = run_plan(raw, name)
            if plan is None:
                raise ValueError(f"the scenario map has no test set {name}")
            plans.append(plan)
        models = asyncio.run(_collected(settings))
    except (ValueError, RuntimeError, OSError, psycopg.Error, GoogleAPIError, GoogleAuthError) as e:
        logger.error("RUN_FAILED", error=str(e))
        raise click.ClickException(str(e)) from e
    runs, skipped = planned_runs(models, plans, catalog_models())
    if dry_run:
        for run in runs:
            click.echo(json.dumps({"event": "would_start", "args": list(run.args)}))
        click.echo(
            json.dumps({"event": "s2s_daily_dry_run", "runs": len(runs), "skipped": skipped})
        )
        return
    done = start_runs(job, runs, at_once)
    done.skipped[:0] = skipped
    click.echo(
        json.dumps(
            {
                "event": "s2s_daily_done",
                "started": done.started,
                "skipped": done.skipped,
                "failed": done.failed,
                "stopped": done.stopped,
            }
        )
    )
    if not done.started and (done.failed or done.stopped):
        raise click.ClickException("no run could be started")
