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


async def test_a_partner_key_is_refused(client: AsyncClient, postgresql: Any) -> None:
    partner = {"Authorization": "Bearer ak_partner"}
    assert (await client.post(URL, json=SIMULATION, headers=partner)).status_code == 403

    assert _queued(postgresql) == []
