# Copyright 2026 The Coval Benchmarks Authors
# SPDX-License-Identifier: Apache-2.0
"""Queued simulations get their Coval scores, then leave the queue."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

import httpx
import psycopg
from pytest_postgresql.factories import postgresql

from coval_bench.db.s2s_store import Simulation, enqueue
from coval_bench.s2s.fetch_queue import fetch_queued
from tests.unit.conftest import apply_migrations, open_pool

fetch_pg = postgresql("pg_proc")

NOW = datetime(2026, 12, 8, 12, tzinfo=UTC)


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


def _coval(metrics: dict[str, list[dict[str, Any]]]) -> httpx.AsyncClient:
    def handler(request: httpx.Request) -> httpx.Response:
        simulation_id = request.url.path.split("/")[2]
        if simulation_id not in metrics:
            return httpx.Response(404)
        return httpx.Response(200, json={"metrics": metrics[simulation_id]})

    return httpx.AsyncClient(base_url="https://coval.test", transport=httpx.MockTransport(handler))


def _state(conn: psycopg.Connection[Any]) -> tuple[list[tuple[Any, ...]], list[tuple[Any, ...]]]:
    results = conn.execute(
        "SELECT simulation_id, metric, value, model FROM benchmarks_v2.s2s_results"
        " ORDER BY simulation_id, metric"
    ).fetchall()
    queue = conn.execute(
        "SELECT simulation_id FROM benchmarks_v2.s2s_fetch_queue ORDER BY simulation_id"
    ).fetchall()
    return results, queue


async def test_scores_land_and_finished_simulations_leave(
    fetch_pg: psycopg.Connection[Any],
) -> None:
    apply_migrations(fetch_pg)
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
                {"metric_id": "latency", "value": 812.5},
                {"metric_id": "verdict", "value": "PASS"},
            ],
            "sim-scoring": [
                {"metric_id": "latency", "value": 640.0},
                {"metric_id": "judge", "value": None},
            ],
        }
    )

    async with coval:
        await fetch_queued(pool, coval, NOW)
    await pool.close()

    assert _state(fetch_pg) == (
        [
            ("sim-done", "latency", 812.5, "gpt-realtime-2"),
            ("sim-scoring", "latency", 640.0, "gpt-realtime-2"),
        ],
        [("sim-scoring",)],
    )


async def test_a_refetch_replaces_the_score(fetch_pg: psycopg.Connection[Any]) -> None:
    apply_migrations(fetch_pg)
    pool = await open_pool(fetch_pg)
    simulation = _simulation("sim-1", NOW - timedelta(hours=2))

    for value in (1.0, 0.5):
        await enqueue(pool, simulation)
        async with _coval({"sim-1": [{"metric_id": "judge", "value": value}]}) as coval:
            await fetch_queued(pool, coval, NOW)
    await pool.close()

    assert _state(fetch_pg) == ([("sim-1", "judge", 0.5, "gpt-realtime-2")], [])


async def test_a_malformed_reply_does_not_stop_the_pass(fetch_pg: psycopg.Connection[Any]) -> None:
    apply_migrations(fetch_pg)
    pool = await open_pool(fetch_pg)
    await enqueue(pool, _simulation("sim-bad", NOW - timedelta(hours=3)))
    await enqueue(pool, _simulation("sim-good", NOW - timedelta(hours=2)))
    coval = _coval(
        {
            "sim-bad": [{"value": 1.0}],
            "sim-good": [{"metric_id": "judge", "value": 0.5}],
        }
    )

    async with coval:
        await fetch_queued(pool, coval, NOW)
    await pool.close()

    assert _state(fetch_pg) == ([("sim-good", "judge", 0.5, "gpt-realtime-2")], [("sim-bad",)])


async def test_a_score_that_is_not_a_number_counts_as_unscored(
    fetch_pg: psycopg.Connection[Any],
) -> None:
    apply_migrations(fetch_pg)
    pool = await open_pool(fetch_pg)
    await enqueue(pool, _simulation("sim-1", NOW - timedelta(hours=2)))
    reply = b'{"metrics": [{"metric_id": "latency", "value": 640.0},' + (
        b' {"metric_id": "judge", "value": NaN}, {"metric_id": "length", "value": Infinity}]}'
    )
    transport = httpx.MockTransport(lambda request: httpx.Response(200, content=reply))

    async with httpx.AsyncClient(base_url="https://coval.test", transport=transport) as coval:
        await fetch_queued(pool, coval, NOW)
    await pool.close()

    assert _state(fetch_pg) == ([("sim-1", "latency", 640.0, "gpt-realtime-2")], [("sim-1",)])
