# Copyright 2026 The Coval Benchmarks Authors
# SPDX-License-Identifier: Apache-2.0
"""Queued simulations get their Coval scores, then leave the queue."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

import httpx
import psycopg
import pytest
from opentelemetry.sdk.metrics.export import InMemoryMetricReader
from pytest_postgresql.factories import postgresql
from structlog.testing import capture_logs

from coval_bench import telemetry
from coval_bench.config import Settings
from coval_bench.db.s2s_store import Queued, Simulation, enqueue, mark_failed
from coval_bench.s2s.fetch_queue import ALERT_TEXT_LIMIT, _alert_text, fetch_queued, metric_names
from tests.unit.conftest import apply_migrations, open_pool
from tests.unit.test_telemetry import sums

fetch_pg = postgresql("pg_proc")

NOW = datetime(2026, 12, 8, 12, tzinfo=UTC)
NAMES = metric_names(
    {
        "workflow-bank": {
            "v1": {
                "test_set_id": "TS1",
                "metric_ids": {
                    "latency": "m-latency",
                    "corral_turn_latency": "m-corral",
                    "judge": "m-judge",
                    "new": "m-new",
                },
            }
        },
        "interruption-yield": {
            "v1": {
                "metric_ids": {"yielded": "m-yielded", "gate": "m-gate", "stop_latency": "m-stop"}
            }
        },
        "id-roulette": {"v1": {"metric_ids": {"character_error_rate": "m-cer"}}},
        "baseline-interruption": {"v1": {"metric_ids": {"both_answered": "m-both"}}},
        "cut-off": {"v1": {"metric_ids": {"answered_again": "m-answered"}}},
        "stays-in-role": {"v1": {"metric_ids": {"judge": "m-spoken"}}},
        "corrected-number": {"v1": {"metric_ids": {"judge": "m-spoken"}}},
        "any-task": {"v1": {"metric_ids": {"task_passed": "m-passed", "judge": "m-spoken"}}},
    }
)


def _migrate(conn: psycopg.Connection[Any]) -> None:
    apply_migrations(conn)
    conn.execute(
        "INSERT INTO benchmarks_v2.models (modality, provider, model, updated_by_user_id)"
        " VALUES ('S2S', 'openai', 'gpt-realtime-2', 'tests'),"
        " ('S2S', 'openai', 'gpt-live', 'tests')"
    )
    conn.commit()


def _simulation(simulation_id: str, started_at: datetime) -> Simulation:
    return Simulation(
        simulation_id=simulation_id,
        provider="openai",
        model="gpt-realtime-2",
        test_set="workflow-bank.v1",
        test_case="email-1",
        persona="calm",
        started_at=started_at,
    )


def _coval(
    metrics: dict[str, list[dict[str, Any]]],
    transcripts: dict[str, list[dict[str, Any]]] | None = None,
) -> httpx.AsyncClient:
    def handler(request: httpx.Request) -> httpx.Response:
        simulation_id = request.url.path.split("/")[2]
        if not request.url.path.endswith("/metrics"):
            if transcripts is None or simulation_id not in transcripts:
                return httpx.Response(500)
            return httpx.Response(
                200, json={"simulation": {"transcript": transcripts[simulation_id]}}
            )
        if simulation_id not in metrics:
            return httpx.Response(404)
        return httpx.Response(200, json={"metrics": metrics[simulation_id]})

    return httpx.AsyncClient(base_url="https://coval.test", transport=httpx.MockTransport(handler))


def _state(conn: psycopg.Connection[Any]) -> tuple[list[tuple[Any, ...]], list[tuple[Any, ...]]]:
    results = conn.execute(
        "SELECT r.simulation_id, r.metric, r.value, m.model FROM benchmarks_v2.s2s_results r"
        " JOIN benchmarks_v2.models m ON m.id = r.model_id ORDER BY r.simulation_id, r.metric"
    ).fetchall()
    queue = conn.execute(
        "SELECT simulation_id FROM benchmarks_v2.s2s_fetch_queue ORDER BY simulation_id"
    ).fetchall()
    return results, queue


async def test_scores_land_and_finished_simulations_leave(
    fetch_pg: psycopg.Connection[Any],
) -> None:
    _migrate(fetch_pg)
    pool = await open_pool(fetch_pg)
    recent, old = NOW - timedelta(hours=2), NOW - timedelta(days=2)
    for simulation in (
        _simulation("sim-done", recent),
        _simulation("sim-scoring", recent),
        _simulation("sim-old", old),
    ):
        await enqueue(pool, simulation)
    coval = _coval(
        {
            "sim-done": [
                {"metric_id": "m-latency", "value": 0.8125},
                {"metric_id": "m-judge", "value": "YES"},
                {"metric_id": "m-new", "value": 3.0},
                {"metric_id": "m-unmapped", "value": 7.0},
            ],
            "sim-scoring": [
                {"metric_id": "m-latency", "value": 0.64},
                {"metric_id": "m-judge", "value": None},
            ],
        }
    )

    async with coval:
        await fetch_queued(pool, coval, NOW, NAMES)
    await pool.close()

    assert _state(fetch_pg) == (
        [
            ("sim-done", "V2V", 812.5, "gpt-realtime-2"),
            ("sim-done", "WorkflowAdherence", 100.0, "gpt-realtime-2"),
            ("sim-scoring", "V2V", 640.0, "gpt-realtime-2"),
        ],
        [("sim-scoring",)],
    )


async def test_a_refetch_replaces_the_score(fetch_pg: psycopg.Connection[Any]) -> None:
    _migrate(fetch_pg)
    pool = await open_pool(fetch_pg)
    simulation = _simulation("sim-1", NOW - timedelta(hours=2))

    for value in (1.0, 0.5):
        await enqueue(pool, simulation)
        async with _coval({"sim-1": [{"metric_id": "m-judge", "value": value}]}) as coval:
            await fetch_queued(pool, coval, NOW, NAMES)
    await pool.close()

    assert _state(fetch_pg) == ([("sim-1", "WorkflowAdherence", 50.0, "gpt-realtime-2")], [])


async def test_a_malformed_reply_does_not_stop_the_pass(fetch_pg: psycopg.Connection[Any]) -> None:
    _migrate(fetch_pg)
    pool = await open_pool(fetch_pg)
    await enqueue(pool, _simulation("sim-bad", NOW - timedelta(hours=3)))
    await enqueue(pool, _simulation("sim-good", NOW - timedelta(hours=2)))
    coval = _coval(
        {
            "sim-bad": [{"value": 1.0}],
            "sim-good": [{"metric_id": "m-judge", "value": 0.5}],
        }
    )

    async with coval:
        await fetch_queued(pool, coval, NOW, NAMES)
    await pool.close()

    assert _state(fetch_pg) == (
        [("sim-good", "WorkflowAdherence", 50.0, "gpt-realtime-2")],
        [("sim-bad",)],
    )


async def test_a_score_that_is_not_a_number_counts_as_unscored(
    fetch_pg: psycopg.Connection[Any],
) -> None:
    _migrate(fetch_pg)
    pool = await open_pool(fetch_pg)
    await enqueue(pool, _simulation("sim-1", NOW - timedelta(hours=2)))
    reply = b'{"metrics": [{"metric_id": "m-latency", "value": 0.64},' + (
        b' {"metric_id": "m-judge", "value": NaN}, {"metric_id": "m-new", "value": Infinity}]}'
    )
    transport = httpx.MockTransport(lambda request: httpx.Response(200, content=reply))

    async with httpx.AsyncClient(base_url="https://coval.test", transport=transport) as coval:
        await fetch_queued(pool, coval, NOW, NAMES)
    await pool.close()

    assert _state(fetch_pg) == ([("sim-1", "V2V", 640.0, "gpt-realtime-2")], [("sim-1",)])


async def test_a_test_set_scores_under_its_own_metric_names(
    fetch_pg: psycopg.Connection[Any],
) -> None:
    _migrate(fetch_pg)
    pool = await open_pool(fetch_pg)
    simulation = _simulation("sim-1", NOW - timedelta(hours=2)).model_copy(
        update={"test_set": "interruption-yield.v1"}
    )
    await enqueue(pool, simulation)
    coval = _coval(
        {
            "sim-1": [
                {"metric_id": "m-yielded", "value": "NO"},
                {"metric_id": "m-stop", "value": 0.6},
                {"metric_id": "m-latency", "value": 0.5},
            ]
        }
    )

    async with coval:
        await fetch_queued(pool, coval, NOW, NAMES)
    await pool.close()

    assert _state(fetch_pg) == (
        [("sim-1", "InterruptionYielded", 0.0, "gpt-realtime-2")],
        [],
    )


async def _fetch_one(
    fetch_pg: psycopg.Connection[Any],
    test_set: str,
    started_at: datetime,
    metrics: list[dict[str, Any]],
) -> tuple[list[tuple[Any, ...]], list[tuple[Any, ...]]]:
    _migrate(fetch_pg)
    pool = await open_pool(fetch_pg)
    simulation = _simulation("sim-1", started_at).model_copy(update={"test_set": test_set})
    await enqueue(pool, simulation)
    async with _coval({"sim-1": metrics}) as coval:
        await fetch_queued(pool, coval, NOW, NAMES)
    await pool.close()
    return _state(fetch_pg)


async def test_an_error_rate_fraction_is_stored_as_a_percentage(
    fetch_pg: psycopg.Connection[Any],
) -> None:
    state = await _fetch_one(
        fetch_pg,
        "id-roulette.v1",
        NOW - timedelta(hours=2),
        [{"metric_id": "m-cer", "value": 0.25, "status": "COMPLETED"}],
    )

    assert state == ([("sim-1", "CharacterErrorRate", 25.0, "gpt-realtime-2")], [])


async def test_corral_and_coval_latency_are_stored_side_by_side(
    fetch_pg: psycopg.Connection[Any],
) -> None:
    state = await _fetch_one(
        fetch_pg,
        "workflow-bank.v1",
        NOW - timedelta(hours=2),
        [
            {"metric_id": "m-latency", "value": 1.2, "status": "COMPLETED"},
            {"metric_id": "m-corral", "value": 954.26, "status": "COMPLETED"},
        ],
    )

    assert state == (
        [
            ("sim-1", "CorralTurnLatency", 954.3, "gpt-realtime-2"),
            ("sim-1", "V2V", 1200.0, "gpt-realtime-2"),
        ],
        [],
    )


async def test_a_cut_off_call_stores_whether_the_agent_answered_again(
    fetch_pg: psycopg.Connection[Any],
) -> None:
    state = await _fetch_one(
        fetch_pg,
        "cut-off.v1",
        NOW - timedelta(hours=2),
        [{"metric_id": "m-answered", "value": 1, "status": "COMPLETED"}],
    )

    assert state == ([("sim-1", "RepliedAfterInterruption", 100.0, "gpt-realtime-2")], [])


async def test_a_cut_off_call_where_the_caller_never_cut_in_leaves_without_a_score(
    fetch_pg: psycopg.Connection[Any],
) -> None:
    state = await _fetch_one(
        fetch_pg,
        "cut-off.v1",
        NOW - timedelta(hours=2),
        [{"metric_id": "m-answered", "value": None, "status": "COMPLETED"}],
    )

    assert state == ([], [])


@pytest.mark.parametrize(
    ("test_set", "metric"),
    [("stays-in-role.v1", "StayedInRole"), ("corrected-number.v1", "UsedCorrectedNumber")],
)
async def test_a_judged_challenge_stores_its_own_score(
    fetch_pg: psycopg.Connection[Any], test_set: str, metric: str
) -> None:
    state = await _fetch_one(
        fetch_pg,
        test_set,
        NOW - timedelta(hours=2),
        [{"metric_id": "m-spoken", "value": 0, "status": "COMPLETED"}],
    )

    assert state == ([("sim-1", metric, 0.0, "gpt-realtime-2")], [])


async def test_a_task_stores_its_result_and_its_judge_whatever_it_is_called(
    fetch_pg: psycopg.Connection[Any],
) -> None:
    state = await _fetch_one(
        fetch_pg,
        "any-task.v1",
        NOW - timedelta(hours=2),
        [
            {"metric_id": "m-passed", "value": 1, "status": "COMPLETED"},
            {"metric_id": "m-spoken", "value": 0, "status": "COMPLETED"},
        ],
    )

    assert state == (
        [
            ("sim-1", "TaskCompleted", 100.0, "gpt-realtime-2"),
            ("sim-1", "TaskSpokenBehavior", 0.0, "gpt-realtime-2"),
        ],
        [],
    )


async def test_a_call_waits_for_corral_latency_coval_lists_without_a_score(
    fetch_pg: psycopg.Connection[Any],
) -> None:
    _migrate(fetch_pg)
    pool = await open_pool(fetch_pg)
    await enqueue(pool, _simulation("sim-1", NOW - timedelta(hours=2)))
    recording = {"metric_id": "m-latency", "value": 1.2, "status": "COMPLETED"}

    try:
        async with _coval(
            {"sim-1": [recording, {"metric_id": "m-corral", "value": None}]}
        ) as coval:
            await fetch_queued(pool, coval, NOW, NAMES)
        assert _state(fetch_pg) == ([("sim-1", "V2V", 1200.0, "gpt-realtime-2")], [("sim-1",)])

        timer = {"metric_id": "m-corral", "value": 954.26, "status": "COMPLETED"}
        async with _coval({"sim-1": [recording, timer]}) as coval:
            await fetch_queued(pool, coval, NOW, NAMES)
    finally:
        await pool.close()

    assert _state(fetch_pg) == (
        [
            ("sim-1", "CorralTurnLatency", 954.3, "gpt-realtime-2"),
            ("sim-1", "V2V", 1200.0, "gpt-realtime-2"),
        ],
        [],
    )


async def test_a_skipped_metric_or_an_unknown_verdict_does_not_hold_the_simulation(
    fetch_pg: psycopg.Connection[Any],
) -> None:
    state = await _fetch_one(
        fetch_pg,
        "interruption-yield.v1",
        NOW - timedelta(hours=2),
        [
            {"metric_id": "m-yielded", "value": "UNKNOWN", "status": "COMPLETED"},
            {"metric_id": "m-gate", "value": None, "status": "SKIPPED"},
            {"metric_id": "m-stop", "value": None, "status": "IN_PROGRESS"},
        ],
    )

    assert state == ([], [])


async def test_a_test_set_the_map_does_not_have_stays_queued(
    fetch_pg: psycopg.Connection[Any],
) -> None:
    state = await _fetch_one(
        fetch_pg,
        "interruption-yield.v2",
        NOW - timedelta(hours=2),
        [{"metric_id": "m-yielded", "value": "YES", "status": "COMPLETED"}],
    )

    assert state == ([], [("sim-1",)])


@pytest.mark.parametrize(
    ("metrics", "stored"),
    [
        (
            [{"metric_id": "m-yielded", "value": "N/A"}, {"metric_id": "m-gate", "value": 1.0}],
            ("sim-1", "InterruptionCueLanded", 1.0, "gpt-realtime-2"),
        ),
        (
            [{"metric_id": "m-gate", "value": "soon"}, {"metric_id": "m-yielded", "value": "YES"}],
            ("sim-1", "InterruptionYielded", 100.0, "gpt-realtime-2"),
        ),
    ],
)
async def test_a_value_outside_the_contract_keeps_the_simulation_queued(
    fetch_pg: psycopg.Connection[Any], metrics: list[dict[str, Any]], stored: tuple[Any, ...]
) -> None:
    state = await _fetch_one(fetch_pg, "interruption-yield.v1", NOW - timedelta(hours=2), metrics)

    assert state == ([stored], [("sim-1",)])


async def test_a_test_set_with_nothing_we_store_leaves_the_queue(
    fetch_pg: psycopg.Connection[Any],
) -> None:
    state = await _fetch_one(
        fetch_pg,
        "baseline-interruption.v1",
        NOW - timedelta(hours=2),
        [{"metric_id": "m-both", "value": "YES", "status": "COMPLETED"}],
    )

    assert state == ([], [])


async def test_a_call_that_fails_after_some_scores_landed_loses_them(
    fetch_pg: psycopg.Connection[Any],
) -> None:
    _migrate(fetch_pg)
    pool = await open_pool(fetch_pg)
    await enqueue(pool, _simulation("sim-failed", NOW - timedelta(hours=2)))
    coval = _coval(
        {
            "sim-failed": [
                {"metric_id": "m-latency", "value": 0.64},
                {"metric_id": "m-judge", "value": None},
            ]
        }
    )

    async with coval:
        await fetch_queued(pool, coval, NOW, NAMES)
        stored, _ = _state(fetch_pg)
        await mark_failed(pool, "sim-failed", "relay_broke")
        await fetch_queued(pool, coval, NOW, NAMES)
    await pool.close()

    assert [row[0] for row in stored] == ["sim-failed"]
    assert _state(fetch_pg) == ([], [])


CALLER_SPOKE_LAST = [
    {"role": "assistant", "content": "Your name?", "start_offset": 1, "end_offset": 3},
    {"role": "user", "content": "Oscar Frost.", "start_offset": 4, "end_offset": 6},
    {"role": "tool", "name": "end_conversation", "content": "{}", "start_offset": 126},
]
AGENT_SPOKE_LAST = [
    {"role": "user", "content": "Oscar Frost.", "start_offset": 1, "end_offset": 3},
    {"role": "assistant", "content": "Your number?", "start_offset": 4, "end_offset": 6},
    {"role": "tool", "name": "end_conversation", "content": "{}", "start_offset": 126},
]


@pytest.mark.parametrize("label", ["went_silent", "agent_went_silent", "caller_went_silent"])
async def test_a_silent_call_is_scored_when_the_agent_stopped_talking(
    fetch_pg: psycopg.Connection[Any], label: str
) -> None:
    _migrate(fetch_pg)
    pool = await open_pool(fetch_pg)
    await enqueue(pool, _simulation("sim-silent", NOW - timedelta(hours=2)))
    await mark_failed(pool, "sim-silent", label)
    coval = _coval(
        {"sim-silent": [{"metric_id": "m-judge", "value": 0.75}]},
        {"sim-silent": CALLER_SPOKE_LAST},
    )

    async with coval:
        await fetch_queued(pool, coval, NOW, NAMES)
    await pool.close()

    results, queue = _state(fetch_pg)
    assert [(row[0], row[2]) for row in results] == [("sim-silent", 75.0)]
    assert queue == []


@pytest.mark.parametrize("label", ["went_silent", "agent_went_silent", "caller_went_silent"])
async def test_a_silent_call_leaves_without_scores_when_the_caller_stopped_talking(
    fetch_pg: psycopg.Connection[Any], label: str
) -> None:
    _migrate(fetch_pg)
    pool = await open_pool(fetch_pg)
    await enqueue(pool, _simulation("sim-silent", NOW - timedelta(hours=2)))
    await mark_failed(pool, "sim-silent", label)
    coval = _coval(
        {"sim-silent": [{"metric_id": "m-judge", "value": 0.75}]},
        {"sim-silent": AGENT_SPOKE_LAST},
    )

    with capture_logs() as logs:
        async with coval:
            await fetch_queued(pool, coval, NOW, NAMES)
    await pool.close()

    assert _state(fetch_pg) == ([], [])
    (left,) = [log for log in logs if log["event"] == "s2s_fetch_gave_up"]
    assert (left["outcome"], left["failure"]) == ("caller_went_silent", label)


async def test_a_silent_call_waits_while_coval_cannot_give_its_transcript(
    fetch_pg: psycopg.Connection[Any],
) -> None:
    _migrate(fetch_pg)
    pool = await open_pool(fetch_pg)
    await enqueue(pool, _simulation("sim-silent", NOW - timedelta(hours=2)))
    await mark_failed(pool, "sim-silent", "went_silent")
    coval = _coval({"sim-silent": [{"metric_id": "m-judge", "value": 0.75}]})

    with capture_logs() as logs:
        async with coval:
            await fetch_queued(pool, coval, NOW, NAMES)
            waiting = _state(fetch_pg)
            await fetch_queued(pool, coval, NOW + timedelta(days=1), NAMES)
    await pool.close()

    assert waiting == ([], [("sim-silent",)])
    assert _state(fetch_pg) == ([], [])
    (left,) = [log for log in logs if log["event"] == "s2s_fetch_gave_up"]
    assert left["outcome"] == "call_failed_in_corral"


async def test_a_silent_call_waits_while_its_transcript_cannot_say_who_went_silent(
    fetch_pg: psycopg.Connection[Any],
) -> None:
    _migrate(fetch_pg)
    pool = await open_pool(fetch_pg)
    await enqueue(pool, _simulation("sim-silent", NOW - timedelta(hours=2)))
    await mark_failed(pool, "sim-silent", "went_silent")
    coval = _coval(
        {"sim-silent": [{"metric_id": "m-judge", "value": 0.75}]},
        {"sim-silent": CALLER_SPOKE_LAST[:2]},
    )

    async with coval:
        await fetch_queued(pool, coval, NOW, NAMES)
        waiting = _state(fetch_pg)
        await fetch_queued(pool, coval, NOW + timedelta(days=1), NAMES)
    await pool.close()

    assert waiting == ([], [("sim-silent",)])
    assert _state(fetch_pg) == ([], [])


async def test_a_call_that_failed_another_way_leaves_without_asking_for_its_transcript(
    fetch_pg: psycopg.Connection[Any],
) -> None:
    _migrate(fetch_pg)
    pool = await open_pool(fetch_pg)
    await enqueue(pool, _simulation("sim-broke", NOW - timedelta(hours=2)))
    await mark_failed(pool, "sim-broke", "relay_broke")
    asked: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        asked.append(request.url.path)
        return httpx.Response(500)

    coval = httpx.AsyncClient(base_url="https://coval.test", transport=httpx.MockTransport(handler))
    async with coval:
        await fetch_queued(pool, coval, NOW, NAMES)
    await pool.close()

    assert _state(fetch_pg) == ([], [])
    assert asked == []


async def test_each_simulation_leaving_is_logged_and_counted_with_how_it_ended(
    fetch_pg: psycopg.Connection[Any],
) -> None:
    _migrate(fetch_pg)
    pool = await open_pool(fetch_pg)
    recent, old = NOW - timedelta(hours=2), NOW - timedelta(days=2)
    queued = {
        "sim-stored": ("workflow-bank.v1", recent),
        "sim-failed": ("workflow-bank.v1", recent),
        "sim-waiting": ("workflow-bank.v1", recent),
        "sim-never": ("workflow-bank.v1", old),
        "sim-unmapped": ("interruption-yield.v2", old),
        "sim-none-ours": ("baseline-interruption.v1", recent),
        "sim-unknown": ("interruption-yield.v1", recent),
        "sim-unreadable": ("interruption-yield.v1", old),
        "sim-unreachable": ("workflow-bank.v1", old),
    }
    for simulation_id, (test_set, started_at) in queued.items():
        simulation = _simulation(simulation_id, started_at)
        await enqueue(pool, simulation.model_copy(update={"test_set": test_set}))
    await mark_failed(pool, "sim-failed", "relay_broke")
    await mark_failed(pool, "sim-not-queued", "relay_broke")
    coval = _coval(
        {
            "sim-stored": [{"metric_id": "m-judge", "value": "YES"}],
            "sim-failed": [{"metric_id": "m-judge", "value": "YES"}],
            "sim-waiting": [],
            "sim-never": [{"metric_id": "m-judge", "value": None}],
            "sim-unmapped": [{"metric_id": "m-yielded", "value": "YES"}],
            "sim-none-ours": [{"metric_id": "m-both", "value": "YES"}],
            "sim-unknown": [{"metric_id": "m-yielded", "value": "UNKNOWN"}],
            "sim-unreadable": [{"metric_id": "m-gate", "value": "soon"}],
        }
    )
    reader = InMemoryMetricReader()
    telemetry.configure_metrics(
        Settings(database_url="postgresql://u:p@localhost:5432/x"), readers=[reader]
    )

    try:
        with capture_logs() as logs:
            async with coval:
                await fetch_queued(pool, coval, NOW, NAMES)
        counted = sums(reader, telemetry.S2S_FETCH_COUNTER)
    finally:
        telemetry.shutdown_metrics()
        await pool.close()

    expected = {
        "sim-stored": "scores_stored",
        "sim-failed": "call_failed_in_corral",
        "sim-never": "scores_never_arrived",
        "sim-unmapped": "test_set_not_in_scenario_map",
        "sim-none-ours": "test_set_stores_no_metrics",
        "sim-unknown": "coval_gave_no_score",
        "sim-unreadable": "score_unreadable",
        "sim-unreachable": "coval_api_unreachable",
    }
    results, queue = _state(fetch_pg)
    assert queue == [("sim-waiting",)]
    assert "sim-failed" not in {row[0] for row in results}
    (failed,) = [log for log in logs if log.get("simulation_id") == "sim-failed"]
    assert failed["failure"] == "relay_broke"
    gave_up = {
        log["simulation_id"]: (log["outcome"], log["model"], log["test_set"])
        for log in logs
        if log["event"] == "s2s_fetch_gave_up"
    }
    assert gave_up == {
        simulation_id: (outcome, "gpt-realtime-2", queued[simulation_id][0])
        for simulation_id, outcome in expected.items()
        if outcome != "scores_stored"
    }
    assert sorted(dict(labels)["outcome"] for labels in counted) == sorted(expected.values())
    assert sum(counted.values()) == len(expected)
    (summary,) = [log for log in logs if log["event"] == "s2s_fetch_pass"]
    assert (summary["queued"], summary["still_waiting"]) == (9, 1)
    assert summary["call_failed_in_corral"] == 1


async def test_a_metric_coval_never_scored_gets_one_alert_per_test_set(
    fetch_pg: psycopg.Connection[Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    _migrate(fetch_pg)
    pool = await open_pool(fetch_pg)
    old = NOW - timedelta(days=2)
    calls = {
        "sim-a": {"model": "gpt-realtime-2", "persona": "calm"},
        "sim-b": {"model": "gpt-live", "persona": "noisy"},
        "sim-c": {"model": "gpt-live", "persona": "calm", "test_set": "interruption-yield.v1"},
        "sim-fresh": {"started_at": NOW - timedelta(hours=2)},
    }
    for simulation_id, fields in calls.items():
        await enqueue(pool, _simulation(simulation_id, old).model_copy(update=fields))
    judge_failed = [{"metric_id": "m-judge", "value": None, "status": "FAILED"}]
    coval = _coval(
        {
            "sim-a": [{"metric_id": "m-latency", "value": 1.2}, *judge_failed],
            "sim-b": judge_failed,
            "sim-c": [],
            "sim-fresh": judge_failed,
        }
    )
    alerts: list[tuple[str | None, dict[str, Any]]] = []
    monkeypatch.setattr(
        "coval_bench.s2s.fetch_queue.publish_coval_failure",
        lambda topic, **alert: alerts.append((topic, alert)),
    )

    try:
        with capture_logs() as logs:
            async with coval:
                await fetch_queued(pool, coval, NOW, NAMES, "projects/p/topics/alerts")
    finally:
        await pool.close()

    assert alerts == [
        (
            "projects/p/topics/alerts",
            {
                "job": "s2s-fetch-queue",
                "failure": "any metric scoring",
                "error": (
                    "Coval never scored any metric. Calls: 1. Personas: calm. Models: gpt-live"
                ),
                "scenario": "interruption-yield.v1",
            },
        ),
        (
            "projects/p/topics/alerts",
            {
                "job": "s2s-fetch-queue",
                "failure": "WorkflowAdherence scoring",
                "error": (
                    "Coval never scored WorkflowAdherence. Calls: 2. Personas: calm, noisy. "
                    "Models: gpt-live, gpt-realtime-2"
                ),
                "scenario": "workflow-bank.v1",
            },
        ),
    ]
    gave_up = {
        log["simulation_id"]: (log["persona"], log.get("unscored"))
        for log in logs
        if log["event"] == "s2s_fetch_gave_up"
    }
    assert gave_up == {
        "sim-a": ("calm", ["WorkflowAdherence"]),
        "sim-b": ("noisy", ["WorkflowAdherence"]),
        "sim-c": ("calm", None),
    }


def test_an_alert_counts_the_models_that_do_not_fit() -> None:
    calls = [
        Queued(
            **_simulation(f"sim-{n}", NOW).model_dump(exclude={"model"}),
            model=f"model-{n:02}",
            model_id=n,
        )
        for n in range(40)
    ]

    text = _alert_text("WorkflowAdherence", calls)

    assert len(text) <= ALERT_TEXT_LIMIT
    assert text.startswith(
        "Coval never scored WorkflowAdherence. Calls: 40. Personas: calm. Models: model-00, "
    )
    shown = text.count("model-")
    assert 0 < shown < 40
    assert text.endswith(f" and {40 - shown} more")
