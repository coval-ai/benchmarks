# Copyright 2026 The Coval Benchmarks Authors
# SPDX-License-Identifier: Apache-2.0

"""Move scores for queued simulations from Coval into ``s2s_results`` (hourly Cloud Run job).

A score is stored under our metric's code and on our scale, using the same names and
conversions as the run fetch; a metric we have no code for is left out. A simulation
leaves the queue once each metric we store has a score, was skipped by Coval or got an
UNKNOWN verdict, or a day after it started. One whose call Corral says failed leaves
without scores, losing any it already had. A call Corral hung up for going silent is
sorted by Coval's transcript first: it is scored like any other when the agent stopped
talking, leaves without scores when the caller did, and waits while the transcript can't
say. One whose test set isn't in the
scenario map waits out the day. Each one leaving is logged and counted with how it ended
(``Outcome``).
"""

from __future__ import annotations

import asyncio
import math
from collections import Counter, defaultdict
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from enum import StrEnum
from typing import Any

import click
import httpx
import structlog
from psycopg_pool import AsyncConnectionPool
from pydantic import BaseModel, TypeAdapter, field_validator

from coval_bench import telemetry
from coval_bench.alerts import publish_coval_failure
from coval_bench.config import get_settings
from coval_bench.db.conn import lifespan_pool
from coval_bench.db.s2s_store import Queued, discard, queued, save
from coval_bench.logging import configure_logging
from coval_bench.registries.metrics import Metric
from coval_bench.s2s.coval_runs import coval_client
from coval_bench.s2s.rows import VALUE_MAPPERS, InvalidInstructionVerdict
from coval_bench.s2s.scenario_map import metric_codes, read_scenario_map
from coval_bench.s2s.transcript import SilentSide, who_went_silent

logger = structlog.get_logger("coval_bench.s2s.fetch_queue")

GIVE_UP_AFTER = timedelta(days=1)
NO_METRICS = "any metric"
ALERT_TEXT_LIMIT = 300
MAY_HAVE_NO_VALUE = frozenset({Metric.REPLIED_AFTER_INTERRUPTION})
WENT_SILENT = frozenset({"went_silent", "agent_went_silent", "caller_went_silent"})


class Outcome(StrEnum):
    """How a simulation left the queue."""

    SCORES_STORED = "scores_stored"
    CALL_FAILED_IN_CORRAL = "call_failed_in_corral"
    CALLER_WENT_SILENT = "caller_went_silent"
    SCORES_NEVER_ARRIVED = "scores_never_arrived"
    TEST_SET_NOT_IN_SCENARIO_MAP = "test_set_not_in_scenario_map"
    TEST_SET_STORES_NO_METRICS = "test_set_stores_no_metrics"
    COVAL_GAVE_NO_SCORE = "coval_gave_no_score"
    SCORE_UNREADABLE = "score_unreadable"
    COVAL_API_UNREACHABLE = "coval_api_unreachable"


class _TestSet(BaseModel):
    metric_ids: dict[str, str] = {}


def metric_names(scenario_map: object) -> dict[str, dict[str, str]]:
    """Each test set's Coval metric ids and the scenario map's name for them."""
    scenarios = TypeAdapter(dict[str, dict[str, _TestSet]]).validate_python(scenario_map)
    return {
        f"{scenario}.{version}": {coval_id: name for name, coval_id in test_set.metric_ids.items()}
        for scenario, versions in scenarios.items()
        for version, test_set in versions.items()
    }


class _Metric(BaseModel):
    metric_id: str
    value: float | str | list[Any] | None = None
    status: str | None = None

    @field_validator("value")
    @classmethod
    def _not_a_number_is_unscored(cls, value: object) -> object:
        return None if isinstance(value, float) and not math.isfinite(value) else value


class _Metrics(BaseModel):
    """Coval's reply to ``GET /simulations/{id}/metrics``."""

    metrics: list[_Metric] = []


def _left(simulation: Queued, outcome: Outcome, unscored: Sequence[str] = ()) -> None:
    """Count a simulation leaving the queue, and log one that left without scores.

    *unscored* is the metrics Coval listed for it and never scored.
    """
    telemetry.record_s2s_fetch(
        provider=simulation.provider,
        model=simulation.model,
        test_set=simulation.test_set,
        outcome=outcome,
    )
    if outcome is Outcome.SCORES_STORED:
        return
    logger.warning(
        "s2s_fetch_gave_up",
        simulation_id=simulation.simulation_id,
        provider=simulation.provider,
        model=simulation.model,
        test_set=simulation.test_set,
        test_case=simulation.test_case,
        persona=simulation.persona,
        outcome=outcome,
        **({"unscored": list(unscored)} if unscored else {}),
        **({"failure": simulation.last_error} if simulation.last_error else {}),
    )


async def _silent_side(client: httpx.AsyncClient, simulation: Queued) -> SilentSide | None:
    """Who went silent in a call Corral hung up, by Coval's transcript.

    ``None`` when the call failed another way or the transcript can't say.
    """
    if simulation.last_error not in WENT_SILENT:
        return None
    resp = await client.get(f"/simulations/{simulation.simulation_id}")
    resp.raise_for_status()
    detail = resp.json()
    sim = detail.get("simulation") if isinstance(detail, dict) else None
    return who_went_silent(sim) if isinstance(sim, dict) else None


def _alert_text(metric: str, calls: Sequence[Queued]) -> str:
    """What Coval never scored, on how many calls, for which personas and models.

    Slack shows ``ALERT_TEXT_LIMIT`` characters, so models that don't fit are counted.
    """
    personas = sorted({call.persona for call in calls})
    models = sorted({call.model for call in calls})
    text = f"Coval never scored {metric}. Calls: {len(calls)}. Personas: {', '.join(personas)}."
    shown: list[str] = []
    for model in models:
        hidden = len(models) - len(shown) - 1
        more = f" and {hidden} more" if hidden else ""
        if len(f"{text} Models: {', '.join([*shown, model])}{more}") > ALERT_TEXT_LIMIT:
            break
        shown.append(model)
    hidden = len(models) - len(shown)
    if not shown:
        return f"{text} Models: {hidden}"
    return f"{text} Models: {', '.join(shown)}{f' and {hidden} more' if hidden else ''}"


async def fetch_queued(
    pool: AsyncConnectionPool[Any],
    client: httpx.AsyncClient,
    now: datetime,
    names: dict[str, dict[str, str]],
    alerts_topic: str | None = None,
) -> None:
    """One pass over the queue. *names* is ``metric_names`` of the scenario map.

    A metric Coval never scored gets one alert per test set on *alerts_topic*.
    """
    simulations = await queued(pool)
    outcomes: Counter[Outcome] = Counter()
    never_scored: defaultdict[tuple[str, str], list[Queued]] = defaultdict(list)
    for simulation in simulations:
        expired = now - simulation.started_at > GIVE_UP_AFTER
        if simulation.last_error:
            try:
                silent = await _silent_side(client, simulation)
            except (httpx.HTTPError, ValueError) as exc:
                logger.warning(
                    "s2s_fetch_failed", simulation_id=simulation.simulation_id, error=str(exc)
                )
                silent = None
            if silent is None and simulation.last_error in WENT_SILENT and not expired:
                continue
            if silent is not SilentSide.AGENT:
                failed = (
                    Outcome.CALLER_WENT_SILENT
                    if silent is SilentSide.CALLER
                    else Outcome.CALL_FAILED_IN_CORRAL
                )
                await discard(pool, simulation.simulation_id)
                outcomes[failed] += 1
                _left(simulation, failed)
                continue
        unreachable = False
        try:
            resp = await client.get(
                f"/simulations/{simulation.simulation_id}/metrics",
                params={"page_size": 1000, "view": "BASIC"},
            )
            resp.raise_for_status()
            metrics = _Metrics.model_validate_json(resp.content).metrics
        except (httpx.HTTPError, ValueError) as exc:
            logger.warning(
                "s2s_fetch_failed", simulation_id=simulation.simulation_id, error=str(exc)
            )
            metrics = []
            unreachable = True
        ids = names.get(simulation.test_set, {})
        codes = metric_codes(simulation.test_set, ids.values())
        values: dict[str, float] = {}
        unsettled = not metrics
        ours = unreadable = False
        unscored: list[str] = []
        for metric in metrics:
            code = codes.get(ids.get(metric.metric_id, ""))
            if code is None:
                continue
            ours = True
            if metric.value is None and (
                metric.status == "SKIPPED"
                or (metric.status == "COMPLETED" and code in MAY_HAVE_NO_VALUE)
            ):
                continue
            score: float | None = None
            try:
                converted = VALUE_MAPPERS[code](metric.value)
            except InvalidInstructionVerdict:
                pass
            else:
                if converted is None:
                    continue
                score = converted[0]
            if score is None:
                unsettled = True
                unscored.append(code.value)
                if metric.value is not None:
                    unreadable = True
                    logger.warning(
                        "s2s_value_invalid",
                        simulation_id=simulation.simulation_id,
                        metric=code.value,
                        value=str(metric.value),
                    )
                continue
            values[code.value] = score
        scored = not unsettled and simulation.test_set in names
        outcome: Outcome | None = None
        if scored and values:
            outcome = Outcome.SCORES_STORED
        elif scored:
            outcome = Outcome.COVAL_GAVE_NO_SCORE if ours else Outcome.TEST_SET_STORES_NO_METRICS
        elif expired and unreachable:
            outcome = Outcome.COVAL_API_UNREACHABLE
        elif expired and simulation.test_set not in names:
            outcome = Outcome.TEST_SET_NOT_IN_SCENARIO_MAP
        elif expired:
            outcome = Outcome.SCORE_UNREADABLE if unreadable else Outcome.SCORES_NEVER_ARRIVED
        await save(pool, simulation, values, done=outcome is not None)
        if outcome is None:
            continue
        outcomes[outcome] += 1
        _left(simulation, outcome, unscored)
        if outcome in (Outcome.SCORES_NEVER_ARRIVED, Outcome.SCORE_UNREADABLE):
            for metric in unscored or [NO_METRICS]:
                never_scored[simulation.test_set, metric].append(simulation)
    for (test_set, metric), calls in sorted(never_scored.items()):
        publish_coval_failure(
            alerts_topic,
            job="s2s-fetch-queue",
            failure=f"{metric} scoring",
            error=_alert_text(metric, calls),
            scenario=test_set,
        )
    logger.info(
        "s2s_fetch_pass",
        queued=len(simulations),
        still_waiting=len(simulations) - sum(outcomes.values()),
        **{outcome.value: count for outcome, count in outcomes.items()},
    )


async def _main() -> None:
    settings = get_settings()
    names = metric_names(read_scenario_map(settings.s2s_scenario_map_uri.strip()))
    async with lifespan_pool(settings) as pool, coval_client(settings) as client:
        await fetch_queued(pool, client, datetime.now(UTC), names, settings.alerts_topic)


@click.command(name="fetch-s2s-queue")
def fetch_s2s_queue() -> None:
    """Fetch scores for every queued S2S simulation from Coval."""
    configure_logging(level=get_settings().log_level)
    asyncio.run(_main())
