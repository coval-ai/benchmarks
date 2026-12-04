# Copyright 2026 The Coval Benchmarks Authors
# SPDX-License-Identifier: Apache-2.0

"""/v3/metrics over HTTP."""

from __future__ import annotations

import json
from typing import Any

import psycopg
import pytest
from httpx import AsyncClient

from coval_bench.api.routers import v3_metrics
from coval_bench.config import Settings
from coval_bench.s2s.conditions import condition_for
from coval_bench.s2s.scenario_map import DAILY_ANCHOR, DAILY_JUDGE
from tests.api.conftest import (
    COVAL_ORG,
    GOOGLE_ADMIN_EMAIL,
    _make_db_url,
    bearer,
    mint_google_token,
)

URL = "/v3/metrics"
ACME_ORG = "org_acme"


def _staff() -> dict[str, str]:
    return bearer(sub="user_staff", org_id=COVAL_ORG)


def _acme() -> dict[str, str]:
    return bearer(sub="user_acme", org_id=ACME_ORG)


async def _listed(client: AsyncClient, headers: dict[str, str] | None) -> dict[str, dict[str, Any]]:
    response = await client.get(URL, headers=headers)
    assert response.status_code == 200
    return {metric["code"]: metric for metric in response.json()["metrics"]}


async def test_each_caller_lists_the_metrics_it_may_see(client: AsyncClient) -> None:
    await client.post("/v3/companies", json={"slug": "acme", "name": "Acme"}, headers=_staff())
    await client.put("/v3/companies/acme/org", json={"org_id": ACME_ORG}, headers=_staff())
    patched = await client.patch(
        f"{URL}/CallLength", json={"visibility": "partner"}, headers=_staff()
    )
    assert patched.status_code == 200

    public = await _listed(client, None)
    assert {metric["visibility"] for metric in public.values()} == {"public"}
    assert public["WER"] == {
        "code": "WER",
        "display_name": "Word Error Rate",
        "visibility": "public",
        "collected": None,
        "depends_on": None,
        "retired": None,
        "shared_with": None,
    }

    partner = await _listed(client, _acme())
    assert partner.keys() == public.keys() | {"CallLength"}
    assert partner["CallLength"]["collected"] is None

    staff = await _listed(client, _staff())
    hidden = staff.keys() - partner.keys()
    assert hidden
    assert {staff[code]["visibility"] for code in hidden} == {"coval"}
    assert staff["WER"]["collected"] is True
    assert staff["ExpectedBehaviorAdherence"]["collected"] is False


async def test_only_staff_change_a_metric(client: AsyncClient) -> None:
    for headers in (None, _acme()):
        refused = await client.patch(f"{URL}/WER", json={"collected": False}, headers=headers)
        assert (refused.status_code, refused.json()["error"]["code"]) == (403, "forbidden")

    missing = await client.patch(f"{URL}/Nope", json={"collected": False}, headers=_staff())
    assert missing.status_code == 404
    for body in ({}, {"visibility": "secret"}, {"code": "Renamed"}):
        assert (await client.patch(f"{URL}/WER", json=body, headers=_staff())).status_code == 400

    off = await client.patch(f"{URL}/V2V", json={"collected": False}, headers=_staff())
    assert off.status_code == 200
    assert off.headers["Cache-Control"] == "private, no-store"
    assert off.json() == {
        "code": "V2V",
        "display_name": "Voice-to-Voice Latency",
        "visibility": "public",
        "collected": False,
        "depends_on": None,
        "retired": False,
        "shared_with": None,
    }

    both = await client.patch(
        f"{URL}/V2V", json={"visibility": "coval", "collected": True}, headers=_staff()
    )
    assert (both.json()["visibility"], both.json()["collected"]) == ("coval", True)
    assert "V2V" not in await _listed(client, None)


async def test_staff_see_what_each_switch_does(client: AsyncClient) -> None:
    staff = await _listed(client, _staff())

    assert {
        code: metric["depends_on"] for code, metric in staff.items() if metric["depends_on"]
    } == {
        "TTFARoundtrip": "TTFA",
        "TTFALeadingSilence": "TTFA",
        "InterruptionYielded": "InterruptionCueLanded",
        "BackchannelContinued": "InterruptionCueLanded",
    }
    assert {code for code, metric in staff.items() if metric["retired"]} == {
        "InterruptionRate",
        "ExpectedBehaviorAdherence",
    }


@pytest.mark.parametrize("code", ["InterruptionRate", "ExpectedBehaviorAdherence"])
async def test_a_retired_metric_cannot_be_switched(client: AsyncClient, code: str) -> None:
    before = (await _listed(client, _staff()))[code]["collected"]

    refused = await client.patch(f"{URL}/{code}", json={"collected": not before}, headers=_staff())
    assert refused.status_code == 400
    assert (await _listed(client, _staff()))[code]["collected"] is before

    seen = await client.patch(f"{URL}/{code}", json={"visibility": "coval"}, headers=_staff())
    assert seen.status_code == 200


async def test_a_dependent_metric_turns_on_only_while_its_parent_is_on(
    client: AsyncClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def start(settings: Settings) -> bool:
        return True

    monkeypatch.setattr(v3_metrics, "_start_sync", start)

    async def switch(code: str, on: bool) -> int:
        response = await client.patch(f"{URL}/{code}", json={"collected": on}, headers=_staff())
        return response.status_code

    assert await switch("InterruptionYielded", False) == 200
    assert await switch("InterruptionCueLanded", False) == 200
    assert await switch("InterruptionYielded", True) == 400
    assert (await _listed(client, _staff()))["BackchannelContinued"]["collected"] is True

    assert await switch("InterruptionCueLanded", True) == 200
    assert await switch("InterruptionYielded", True) == 200

    assert await switch("TTFA", False) == 200
    assert await switch("TTFARoundtrip", False) == 200
    assert await switch("TTFARoundtrip", True) == 400


async def test_staff_share_a_partner_metric_with_named_companies(client: AsyncClient) -> None:
    for slug in ("acme", "globex"):
        await client.post("/v3/companies", json={"slug": slug, "name": slug}, headers=_staff())

    async def patch(body: dict[str, Any]) -> tuple[int, Any]:
        response = await client.patch(f"{URL}/TTFA", json=body, headers=_staff())
        return response.status_code, response.json().get("shared_with")

    assert await patch({"shared_with": ["acme"]}) == (400, None)
    assert await patch({"visibility": "public", "shared_with": None}) == (200, None)
    assert await patch({"visibility": "partner", "shared_with": ["nobody"]}) == (400, None)

    assert await patch({"visibility": "partner", "shared_with": ["globex", "acme", "acme"]}) == (
        200,
        ["acme", "globex"],
    )
    assert await patch({"collected": True}) == (200, ["acme", "globex"])
    assert await patch({"shared_with": []}) == (200, [])
    assert await patch({"shared_with": None}) == (200, None)

    await client.put("/v3/companies/acme/org", json={"org_id": ACME_ORG}, headers=_staff())
    assert await patch({"shared_with": ["globex"]}) == (200, ["globex"])
    assert "TTFA" not in await _listed(client, _acme())
    assert await patch({"shared_with": ["acme"]}) == (200, ["acme"])
    assert "TTFA" in await _listed(client, _acme())

    assert await patch({"visibility": "coval"}) == (200, None)
    assert "TTFA" not in await _listed(client, _acme())
    assert await patch({"visibility": "partner"}) == (200, None)


async def test_metrics_still_list_before_the_shared_with_column_exists(
    client: AsyncClient, postgresql: Any
) -> None:
    with psycopg.connect(_make_db_url(postgresql), autocommit=True) as conn:
        conn.execute("ALTER TABLE benchmarks_v2.metrics DROP COLUMN shared_with")

    staff = await _listed(client, _staff())

    assert staff["WER"]["shared_with"] is None
    assert "WER" in await _listed(client, None)


async def test_the_daily_anchor_stays_collected(client: AsyncClient) -> None:
    anchor = f"{URL}/{DAILY_ANCHOR.value}"

    refused = await client.patch(anchor, json={"collected": False}, headers=_staff())
    assert refused.status_code == 400
    assert (await _listed(client, _staff()))[DAILY_ANCHOR.value]["collected"] is True

    hidden = await client.patch(anchor, json={"visibility": "coval"}, headers=_staff())
    assert (hidden.status_code, hidden.json()["collected"]) == (200, True)


async def test_the_daily_judge_can_be_turned_off(
    client: AsyncClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def start(settings: Settings) -> bool:
        return True

    monkeypatch.setattr(v3_metrics, "_start_sync", start)
    judge = f"{URL}/{DAILY_JUDGE.value}"

    off = await client.patch(judge, json={"collected": False}, headers=_staff())

    assert (off.status_code, off.json()["collected"]) == (200, False)
    assert DAILY_ANCHOR is condition_for("s2s-workflow-bank-v1").required


async def test_a_collected_change_starts_the_sync(
    client: AsyncClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    started: list[Settings] = []

    async def start(settings: Settings) -> bool:
        started.append(settings)
        return True

    monkeypatch.setattr(v3_metrics, "_start_sync", start)

    await client.patch(f"{URL}/V2V", json={"visibility": "partner"}, headers=_staff())
    await client.patch(f"{URL}/V2V", json={"collected": True}, headers=_staff())
    await client.patch(f"{URL}/TTFA", json={"collected": False}, headers=_staff())
    assert started == []

    await client.patch(f"{URL}/V2V", json={"collected": False}, headers=_staff())
    assert len(started) == 1


def _google(**claims: Any) -> dict[str, str]:
    return {"Authorization": f"Bearer {mint_google_token(**claims)}"}


@pytest.fixture
def google_admins(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ADMIN_GOOGLE_EMAILS", json.dumps([GOOGLE_ADMIN_EMAIL]))


async def test_a_google_admin_is_staff(google_admins: None, client: AsyncClient) -> None:
    assert (await _listed(client, _google()))["TTFA"]["collected"] is True

    response = await client.patch(f"{URL}/TTFA", json={"visibility": "coval"}, headers=_google())

    assert response.status_code == 200
    assert response.json()["visibility"] == "coval"
    assert "TTFA" not in await _listed(client, None)


@pytest.mark.parametrize(
    "claims",
    [{"email": "stranger@test.example.com"}, {"aud": "another-client"}, {"email_verified": False}],
)
async def test_any_other_google_token_gets_the_public_view(
    google_admins: None, client: AsyncClient, claims: dict[str, Any]
) -> None:
    headers = _google(**claims)

    assert (await _listed(client, headers))["TTFA"]["collected"] is None
    response = await client.patch(f"{URL}/TTFA", json={"visibility": "coval"}, headers=headers)
    assert response.status_code == 403
