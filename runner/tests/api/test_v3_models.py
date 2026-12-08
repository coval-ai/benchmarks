# Copyright 2026 The Coval Benchmarks Authors
# SPDX-License-Identifier: Apache-2.0

"""/v3/models over HTTP."""

from __future__ import annotations

from importlib import import_module
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import psycopg
import pytest
from httpx import AsyncClient

from coval_bench.api.routers import admin_models
from tests.api.conftest import COVAL_ORG, _make_db_url, bearer, set_company_org

ACME_ORG = "org_acme"


def _staff() -> dict[str, str]:
    return bearer(sub="user_staff", org_id=COVAL_ORG)


def _acme() -> dict[str, str]:
    return bearer(sub="user_acme", org_id=ACME_ORG)


def _stranger() -> dict[str, str]:
    return bearer(sub="user_other", org_id="org_other")


@pytest.fixture(autouse=True)
def _empty_registry(postgresql: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    with psycopg.connect(_make_db_url(postgresql), autocommit=True) as conn:
        conn.execute("DELETE FROM benchmarks_v2.model_history")
        conn.execute("DELETE FROM benchmarks_v2.models")
        conn.execute("DELETE FROM benchmarks_v2.companies")
    monkeypatch.setattr(admin_models, "_implemented_providers", lambda modality: None)


async def _model(client: AsyncClient, provider: str, model: str, visibility: str) -> Any:
    body = {"modality": "STT", "provider": provider, "model": model, "visibility": visibility}
    return await client.post("/v3/models", json=body, headers=_staff())


async def _roster(client: AsyncClient, postgresql: Any) -> None:
    """Acme, whose org is ACME_ORG, with a public and a partner model, and a hidden rival."""
    set_company_org(postgresql, "acme", ACME_ORG)
    await _model(client, "acme", "open", "public")
    await _model(client, "acme", "early", "partner")
    await _model(client, "rival", "early", "partner")


async def _models(client: AsyncClient, headers: dict[str, str] | None) -> list[dict[str, Any]]:
    response = await client.get("/v3/models", headers=headers)
    assert response.status_code == 200
    return list(response.json()["models"])


def _names(models: list[dict[str, Any]]) -> list[str]:
    return [f"{model['provider']}/{model['model']}" for model in models]


async def test_each_caller_lists_the_models_it_may_see(
    client: AsyncClient, postgresql: Any
) -> None:
    await _roster(client, postgresql)

    public = await _models(client, None)
    assert _names(public) == ["acme/open"]
    assert (public[0]["collected"], public[0]["arena_enabled"], public[0]["updated_at"]) == (
        True,
        None,
        None,
    )
    assert public[0]["updated_by_org"] is None
    assert _names(await _models(client, _stranger())) == ["acme/open"]
    assert _names(await _models(client, _acme())) == ["acme/open", "acme/early"]

    staff = await _models(client, _staff())
    assert _names(staff) == ["acme/open", "acme/early", "rival/early"]
    assert (staff[0]["collected"], staff[0]["updated_by_org"]) == (True, COVAL_ORG)


async def test_a_retired_model_is_listed_only_while_public(
    client: AsyncClient, postgresql: Any
) -> None:
    set_company_org(postgresql, "acme", ACME_ORG)
    for model, visibility, switches in (
        ("quality-only", "partner", {"latency": False}),
        ("retired", "partner", {"collected": False}),
        ("paused", "public", {"collected": False}),
    ):
        body = {"modality": "STT", "provider": "acme", "model": model, "visibility": visibility}
        response = await client.post("/v3/models", json={**body, **switches}, headers=_staff())
        assert response.status_code == 201

    assert _names(await _models(client, _acme())) == ["acme/quality-only", "acme/paused"]
    assert _names(await _models(client, _staff())) == ["acme/quality-only", "acme/paused"]
    assert _names(await _models(client, None)) == ["acme/paused"]


async def test_a_models_price_is_listed_and_is_null_before_the_column_exists(
    client: AsyncClient, postgresql: Any
) -> None:
    await _model(client, "acme", "open", "public")
    await _model(client, "acme", "free", "public")
    with psycopg.connect(_make_db_url(postgresql), autocommit=True) as conn:
        conn.execute("UPDATE benchmarks_v2.models SET price_usd = 0.45 WHERE model = 'open'")

    priced = {m["model"]: m["price_usd"] for m in await _models(client, None)}

    with psycopg.connect(_make_db_url(postgresql), autocommit=True) as conn:
        conn.execute("ALTER TABLE benchmarks_v2.models DROP COLUMN price_usd")
    unmigrated = {m["model"]: m["price_usd"] for m in await _models(client, None)}

    assert priced == {"open": 0.45, "free": None}
    assert unmigrated == {"open": None, "free": None}


async def test_models_read_before_the_switches_migration_take_both_from_collected(
    client: AsyncClient, postgresql: Any
) -> None:
    await _model(client, "acme", "open", "public")
    await _model(client, "acme", "free", "public")
    switches = import_module(
        "coval_bench.db.migrations.versions.20261208_0077_model_latency_quality"
    )
    with psycopg.connect(_make_db_url(postgresql)) as conn:
        conn.execute("UPDATE benchmarks_v2.models SET latency = false WHERE model = 'open'")
        conn.execute(
            "UPDATE benchmarks_v2.models SET latency = false, quality = false WHERE model = 'free'"
        )
        with patch.object(switches, "op", SimpleNamespace(execute=conn.execute)):
            switches.downgrade()

    unmigrated = {m["model"]: (m["latency"], m["quality"]) for m in await _models(client, None)}

    assert unmigrated == {"open": (True, True), "free": (False, False)}


async def test_staff_set_and_clear_a_models_price_without_changing_its_version(
    client: AsyncClient,
) -> None:
    created = await _model(client, "acme", "open", "public")
    url = f"/v3/models/{created.json()['id']}"

    async def patch(price: float | None, tag: str) -> Any:
        return await client.patch(
            url, json={"price_usd": price}, headers={**_staff(), "If-Match": tag}
        )

    negative = await patch(-1, created.headers["ETag"])
    priced = await patch(0.45, created.headers["ETag"])
    listed = (await _models(client, None))[0]
    cleared = await patch(None, priced.headers["ETag"])

    assert negative.status_code == 400
    assert (priced.status_code, priced.json()["model"]["price_usd"]) == (200, 0.45)
    assert (listed["price_usd"], listed["version"]) == (0.45, created.json()["version"])
    assert (cleared.status_code, cleared.json()["model"]["price_usd"]) == (200, None)


async def test_only_staff_write_models_and_the_org_is_recorded(
    client: AsyncClient, postgresql: Any
) -> None:
    body = {"modality": "STT", "provider": "acme", "model": "open"}
    for headers in (None, _acme()):
        refused = await client.post("/v3/models", json=body, headers=headers)
        assert refused.status_code == 403
        assert refused.json()["error"]["code"] == "forbidden"

    unruly = await client.post(
        "/v3/models", json={**body, "architecture": "cascaded"}, headers=_staff()
    )
    assert (unruly.status_code, unruly.json()["error"]["code"]) == (400, "invalid_request")

    created = await _model(client, "acme", "open", "partner")
    assert created.status_code == 201
    assert created.headers["Cache-Control"] == "private, no-store"
    model_id = created.json()["id"]
    url = f"/v3/models/{model_id}"

    edit = {"display_name": "Acme Open"}
    assert (await client.patch(url, json=edit, headers=_acme())).status_code == 403
    assert (await client.patch(url, json=edit, headers=_staff())).status_code == 428
    patched = await client.patch(
        url, json=edit, headers={**_staff(), "If-Match": created.headers["ETag"]}
    )
    assert patched.status_code == 200
    assert patched.json()["model"]["display_name"] == "Acme Open"

    stale = await client.patch(
        url, json=edit, headers={**_staff(), "If-Match": created.headers["ETag"]}
    )
    assert stale.status_code == 412
    assert stale.json()["error"]["code"] == "precondition_failed"

    with psycopg.connect(_make_db_url(postgresql)) as conn:
        orgs = conn.execute(
            "SELECT DISTINCT changed_by_org_id FROM benchmarks_v2.model_history"
            " WHERE model_id = %s",
            (model_id,),
        ).fetchall()
    assert orgs == [(COVAL_ORG,)]
