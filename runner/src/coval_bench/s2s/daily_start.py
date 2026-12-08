# Copyright 2026 The Coval Benchmarks Authors
# SPDX-License-Identifier: Apache-2.0

"""Start the day's S2S runs: every collected model on each test set named."""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime

import click
import psycopg
import structlog
from google.api_core.exceptions import GoogleAPIError
from google.auth.exceptions import GoogleAuthError

from coval_bench.config import Settings, get_settings
from coval_bench.db.conn import lifespan_pool
from coval_bench.db.metric_store import MetricStore
from coval_bench.db.registry_store import ModelRecord, RegistryStore
from coval_bench.logging import configure_logging
from coval_bench.registries import Benchmark
from coval_bench.registries.models import Architecture, Orchestration
from coval_bench.s2s.corral_start import (
    CorralStartError,
    executions,
    runnable_models,
    start_corral,
)
from coval_bench.s2s.run_plan import RunPlan, run_plan
from coval_bench.s2s.run_start import CannotStart, RunStart, run_start
from coval_bench.s2s.scenario_map import read_scenario_map

logger = structlog.get_logger("coval_bench.s2s.daily_start")

POLL_S = 30.0
LIST_TRIES = 5
WAIT_S = 7200.0
UNLISTED_S = 120.0


@dataclass
class Started:
    """What one pass did, each entry naming its model and test set."""

    started: list[dict[str, str]] = field(default_factory=list)
    skipped: list[dict[str, str]] = field(default_factory=list)
    failed: list[dict[str, str]] = field(default_factory=list)
    not_tried: list[dict[str, str]] = field(default_factory=list)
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
    models: Sequence[ModelRecord],
    plans: Sequence[RunPlan],
    catalog: frozenset[str] | None,
    collected: frozenset[str] | None = None,
    samples: Mapping[str, int] | None = None,
) -> tuple[list[RunStart], list[dict[str, str]]]:
    """(runs to start, runs that cannot start with the reason), one per test set and model.

    ``collected`` is the metrics that are on; a run scores only those of its test set's.
    ``samples`` is how many test cases a test set runs; one it leaves out runs them all.
    """
    runs: list[RunStart] = []
    skipped: list[dict[str, str]] = []
    for plan in plans:
        sample = (samples or {}).get(plan.test_set)
        for record in models:
            name = f"{record.provider}/{record.model}"
            try:
                run = run_start(record, plan, collected=collected, sample=sample)
            except CannotStart as exc:
                skipped.append({"model": name, "test_set": plan.test_set, "reason": str(exc)})
                continue
            if catalog is not None and run.model not in catalog:
                reason = f"Corral's catalog has no {run.model}"
                skipped.append({"model": run.model, "test_set": run.test_set, "reason": reason})
                continue
            runs.append(run)
    return runs, skipped


def sample_sizes(samples: Sequence[str], test_sets: Sequence[str]) -> dict[str, int]:
    """Each ``TEST_SET=N`` as the test set and its size; one not being run is refused."""
    sizes: dict[str, int] = {}
    for sample in samples:
        test_set, _, size = sample.rpartition("=")
        if test_set not in test_sets or not size.isdecimal() or int(size) < 1:
            raise click.ClickException(
                f"--sample takes TEST_SET=N for a test set being run, with N at least 1: {sample}"
            )
        sizes[test_set] = int(size)
    return sizes


def _free_slot(
    job: str,
    run: RunStart,
    at_once: int,
    day: str,
    rerun: bool,
    unlisted: dict[str, float],
    sleep: Callable[[float], None],
    clock: Callable[[], float],
) -> str | None:
    """Wait until fewer than ``at_once`` runs are going; why this run is skipped, if it is.

    ``unlisted`` holds this pass's own starts Cloud Run does not list yet, and the ones
    that may have gone through; they count as going.
    """
    failures = 0
    deadline = clock() + WAIT_S
    while True:
        try:
            listed = list(executions(job))
        except CorralStartError:
            failures += 1
            if failures >= LIST_TRIES:
                raise
            sleep(POLL_S)
            continue
        failures = 0
        names = {execution.name for execution in listed}
        for name, started_at in list(unlisted.items()):
            if name in names or clock() - started_at > UNLISTED_S:
                del unlisted[name]
        for execution in listed:
            if execution.args != run.args:
                continue
            if not execution.finished:
                return f"already running as {execution.name}"
            if not rerun and execution.created[:10] == day:
                return f"already ran today as {execution.name}"
        if sum(not execution.finished for execution in listed) + len(unlisted) < at_once:
            return None
        if clock() >= deadline:
            raise CorralStartError(f"no slot came free in {WAIT_S / 60:.0f} minutes")
        sleep(POLL_S)


def start_runs(
    job: str,
    runs: Sequence[RunStart],
    at_once: int,
    *,
    rerun: bool = False,
    day: str | None = None,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> Started:
    """Start each run on ``job``, at most ``at_once`` going at a time, counting every run on it.

    A run with the same arguments is skipped while it is going, and when it already ran
    on ``day`` (today, in UTC) unless ``rerun``. A start that fails is tried once more
    when it cannot have gone through.
    """
    done = Started()
    day = day or datetime.now(UTC).date().isoformat()
    unlisted: dict[str, float] = {}
    for index, run in enumerate(runs):
        entry = {"model": run.model, "test_set": run.test_set}
        retried = False
        while True:
            try:
                skip = _free_slot(job, run, at_once, day, rerun, unlisted, sleep, clock)
            except CorralStartError as exc:
                done.stopped = str(exc)
                done.not_tried = [
                    {"model": left.model, "test_set": left.test_set} for left in runs[index:]
                ]
                logger.error("s2s_daily_stopped", error=str(exc), **entry)
                return done
            if skip is not None:
                done.skipped.append({**entry, "reason": skip})
                break
            try:
                execution = start_corral(job, list(run.args))
            except CorralStartError as exc:
                if exc.nothing_started and not retried:
                    retried = True
                    logger.warning("s2s_daily_start_retrying", error=str(exc), **entry)
                    sleep(POLL_S)
                    continue
                if not exc.nothing_started:
                    unlisted[f"unanswered {run.model} {run.test_set}"] = clock()
                done.failed.append({**entry, "reason": str(exc)})
                logger.error("s2s_daily_start_failed", error=str(exc), **entry)
                break
            if execution:
                unlisted[execution] = clock()
            done.started.append({**entry, "execution": execution})
            logger.info("s2s_daily_started", execution=execution, **entry)
            break
    return done


async def _collected(settings: Settings) -> tuple[list[ModelRecord], frozenset[str]]:
    """The models to run, and the codes of the metrics that are on."""
    async with lifespan_pool(settings) as pool:
        models = daily_models(await RegistryStore(pool).list_models())
        metrics = frozenset(m.code for m in await MetricStore(pool).metrics() if m.collected)
    return models, metrics


@click.command(name="start-s2s-daily")
@click.option(
    "--test-set",
    "test_sets",
    multiple=True,
    required=True,
    help="Scenario map test set to run, as name.version (repeatable).",
)
@click.option(
    "--sample",
    "samples",
    multiple=True,
    metavar="TEST_SET=N",
    help="Run N test cases of this test set instead of all of them (repeatable).",
)
@click.option(
    "--at-once",
    default=2,
    show_default=True,
    type=click.IntRange(min=1),
    help="Runs going on the Corral job at a time, counting ones started elsewhere.",
)
@click.option("--rerun", is_flag=True, default=False, help="Start runs that already ran today.")
@click.option(
    "--dry-run", is_flag=True, default=False, help="Print what would start; start nothing."
)
def start_s2s_daily(
    test_sets: tuple[str, ...], samples: tuple[str, ...], at_once: int, rerun: bool, dry_run: bool
) -> None:
    """Start every collected S2S model on each test set, on the Corral job.

    A run that cannot start, is already going, or already ran today is skipped and
    reported. A start that fails is tried once more. Every run spends provider credits.
    """
    settings = get_settings()
    configure_logging(level=settings.log_level)
    job = settings.corral_job.strip()
    uri = settings.s2s_scenario_map_uri.strip()
    if not job or not uri:
        raise click.ClickException("CORRAL_JOB and S2S_SCENARIO_MAP_URI must both be set")
    sizes = sample_sizes(samples, test_sets)
    try:
        raw = read_scenario_map(uri)
        plans: list[RunPlan] = []
        for name in dict.fromkeys(test_sets):
            plan = run_plan(raw, name)
            if plan is None:
                raise ValueError(f"the scenario map has no test set {name}")
            plans.append(plan)
        models, collected = asyncio.run(_collected(settings))
    except (ValueError, RuntimeError, OSError, psycopg.Error, GoogleAPIError, GoogleAuthError) as e:
        logger.error("RUN_FAILED", error=str(e))
        raise click.ClickException(str(e)) from e
    catalog = runnable_models(settings.listed_models_uri.strip())
    if catalog is None:
        logger.warning("s2s_daily_catalog_unavailable")
    runs, skipped = planned_runs(models, plans, catalog, collected, sizes)
    if dry_run:
        for run in runs:
            click.echo(json.dumps({"event": "would_start", "args": list(run.args)}))
        click.echo(
            json.dumps(
                {
                    "event": "s2s_daily_dry_run",
                    "runs": len(runs),
                    "skipped": skipped,
                    "catalog_checked": catalog is not None,
                }
            )
        )
        return
    done = start_runs(job, runs, at_once, rerun=rerun)
    done.skipped[:0] = skipped
    click.echo(
        json.dumps(
            {
                "event": "s2s_daily_done",
                "started": done.started,
                "skipped": done.skipped,
                "failed": done.failed,
                "not_tried": done.not_tried,
                "stopped": done.stopped,
                "catalog_checked": catalog is not None,
            }
        )
    )
    if not runs:
        raise click.ClickException("no run can be started")
    if done.stopped:
        raise click.ClickException(
            f"the pass stopped with {len(done.not_tried)} runs never tried: {done.stopped}"
        )
    if not done.started and (done.failed or done.stopped):
        raise click.ClickException("no run could be started")
