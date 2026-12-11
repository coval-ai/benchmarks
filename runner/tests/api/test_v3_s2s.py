# Copyright 2026 The Coval Benchmarks Authors
# SPDX-License-Identifier: Apache-2.0

"""Corral queues each simulation it starts so the fetch worker picks it up."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import psycopg
import pytest
from httpx import AsyncClient

from coval_bench.api import clerk
from tests.api.conftest import COVAL_ORG, EA_ORG, _make_db_url

URL = "/v3/s2s/simulations"
COVAL_KEY = {"Authorization": "Bearer ak_coval"}
SIMULATION = {
    "simulation_id": "sim-1",
    "provider": "openai",
    "model": "gpt-realtime-2",
    "test_set": "workflow-bank.v1",
    "test_case": "email-1",
    "persona": "calm",
    "started_at": "2026-12-08T09:00:00Z",
}


@pytest.fixture(autouse=True)
def _api_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    owners = {"ak_coval": COVAL_ORG, "ak_partner": EA_ORG}

    async def owner(key: str, secret: Any) -> str:
        if key not in owners:
            raise clerk.UnknownApiKey
        return owners[key]

    monkeypatch.setattr(clerk, "api_key_owner", owner)


def _queued(postgresql: Any) -> list[tuple[Any, ...]]:
    with psycopg.connect(_make_db_url(postgresql)) as conn:
        return conn.execute(
            "SELECT simulation_id, provider, model, test_set, test_case, persona, started_at,"
            " last_error FROM benchmarks_v2.s2s_fetch_queue"
        ).fetchall()


async def test_a_simulation_is_queued_once(client: AsyncClient, postgresql: Any) -> None:
    assert (await client.post(URL, json=SIMULATION, headers=COVAL_KEY)).status_code == 204
    resent = {**SIMULATION, "model": "something-else"}
    assert (await client.post(URL, json=resent, headers=COVAL_KEY)).status_code == 204

    assert _queued(postgresql) == [
        (
            "sim-1",
            "openai",
            "gpt-realtime-2",
            "workflow-bank.v1",
            "email-1",
            "calm",
            datetime(2026, 12, 8, 9, tzinfo=UTC),
            None,
        )
    ]


async def test_a_failed_call_is_recorded_on_its_queued_simulation(
    client: AsyncClient, postgresql: Any
) -> None:
    await client.post(URL, json=SIMULATION, headers=COVAL_KEY)
    failure = {"failure": "went_silent"}

    assert (
        await client.post(f"{URL}/sim-1/failure", json=failure, headers=COVAL_KEY)
    ).status_code == 204
    assert (
        await client.post(f"{URL}/sim-gone/failure", json=failure, headers=COVAL_KEY)
    ).status_code == 204
    assert (
        await client.post(f"{URL}/sim-1/failure", json={"failure": "Not A Kind"}, headers=COVAL_KEY)
    ).status_code == 400
    partner = {"Authorization": "Bearer ak_partner"}
    assert (
        await client.post(f"{URL}/sim-1/failure", json=failure, headers=partner)
    ).status_code == 403

    assert [(row[0], row[-1]) for row in _queued(postgresql)] == [("sim-1", "went_silent")]


async def test_a_partner_key_is_refused(client: AsyncClient, postgresql: Any) -> None:
    partner = {"Authorization": "Bearer ak_partner"}
    assert (await client.post(URL, json=SIMULATION, headers=partner)).status_code == 403

    assert _queued(postgresql) == []


def _store(postgresql: Any, simulation_id: str, model: str, started_at: str) -> None:
    with psycopg.connect(_make_db_url(postgresql)) as conn:
        conn.execute(
            "INSERT INTO benchmarks_v2.s2s_results (simulation_id, metric, value, provider,"
            " model, test_set, test_case, persona, started_at, fetched_at)"
            " VALUES (%s, 'V2V', 812.5, 'openai', %s, 'workflow-bank.v1', 'email-1',"
            " 'calm', %s, '2026-12-08T10:00:00Z')",
            (simulation_id, model, started_at),
        )


async def test_results_come_back_newest_first_and_filter_by_model(
    client: AsyncClient, postgresql: Any
) -> None:
    _store(postgresql, "sim-1", "gpt-realtime-2", "2026-12-08T09:00:00Z")
    _store(postgresql, "sim-2", "grok-voice-3.0", "2026-12-08T09:05:00Z")
    row = {
        "metric": "V2V",
        "value": 812.5,
        "provider": "openai",
        "test_set": "workflow-bank.v1",
        "test_case": "email-1",
        "persona": "calm",
        "fetched_at": "2026-12-08T10:00:00Z",
    }
    older = {
        "simulation_id": "sim-1",
        "model": "gpt-realtime-2",
        "started_at": "2026-12-08T09:00:00Z",
        **row,
    }
    newer = {
        "simulation_id": "sim-2",
        "model": "grok-voice-3.0",
        "started_at": "2026-12-08T09:05:00Z",
        **row,
    }

    everything = await client.get("/v3/s2s/results", headers=COVAL_KEY)
    one_model = await client.get(
        "/v3/s2s/results", params={"model": "gpt-realtime-2"}, headers=COVAL_KEY
    )
    newest = await client.get("/v3/s2s/results", params={"limit": 1}, headers=COVAL_KEY)
    this_set = await client.get(
        "/v3/s2s/results", params={"test_set": "workflow-bank.v1"}, headers=COVAL_KEY
    )
    other_set = await client.get(
        "/v3/s2s/results", params={"test_set": "bank.v2"}, headers=COVAL_KEY
    )

    answers = (everything, one_model, newest, this_set, other_set)
    assert [answer.json() for answer in answers] == [
        {"results": [newer, older]},
        {"results": [older]},
        {"results": [newer]},
        {"results": [newer, older]},
        {"results": []},
    ]


async def test_a_stored_score_that_is_not_a_number_is_left_out(
    client: AsyncClient, postgresql: Any
) -> None:
    _store(postgresql, "sim-1", "gpt-realtime-2", "2026-12-08T09:00:00Z")
    with psycopg.connect(_make_db_url(postgresql)) as conn:
        conn.execute(
            "INSERT INTO benchmarks_v2.s2s_results SELECT simulation_id, bad.metric, bad.value,"
            " provider, model, test_set, test_case, persona, started_at, fetched_at"
            " FROM benchmarks_v2.s2s_results, (VALUES ('CallLength', 'NaN'::float8),"
            " ('WER', 'Infinity'::float8), ('TTFS', '-Infinity'::float8))"
            " AS bad(metric, value)"
        )

    answer = await client.get("/v3/s2s/results", headers=COVAL_KEY)

    assert [row["metric"] for row in answer.json()["results"]] == ["V2V"]


async def test_a_row_stored_under_a_coval_metric_id_is_left_out(
    client: AsyncClient, postgresql: Any
) -> None:
    _store(postgresql, "sim-1", "gpt-realtime-2", "2026-12-08T09:00:00Z")
    with psycopg.connect(_make_db_url(postgresql)) as conn:
        conn.execute(
            "INSERT INTO benchmarks_v2.s2s_results SELECT simulation_id, '8GPonLFMriefcEYRkZ8hLf',"
            " 0.8125, provider, model, test_set, test_case, persona, started_at, fetched_at"
            " FROM benchmarks_v2.s2s_results"
        )

    answer = await client.get("/v3/s2s/results", headers=COVAL_KEY)

    assert [(row["metric"], row["value"]) for row in answer.json()["results"]] == [("V2V", 812.5)]


async def test_a_partner_key_cannot_read_results(client: AsyncClient, postgresql: Any) -> None:
    _store(postgresql, "sim-1", "gpt-realtime-2", "2026-12-08T09:00:00Z")
    partner = {"Authorization": "Bearer ak_partner"}

    assert (await client.get("/v3/s2s/results", headers=partner)).status_code == 403
