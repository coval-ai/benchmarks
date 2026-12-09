# Copyright 2026 The Coval Benchmarks Authors
# SPDX-License-Identifier: Apache-2.0

"""The admin registry endpoints over HTTP."""

from __future__ import annotations

import time
from typing import Any, LiteralString

import psycopg
import pytest
from fastapi import FastAPI
from httpx import AsyncClient
from psycopg.types.json import Jsonb

from coval_bench.api.internal import _RETIRED_BOARD_KEYS
from coval_bench.api.routers import admin_models
from coval_bench.api.routers.admin_models import _implemented_providers as _real_implemented
from coval_bench.registries import Benchmark
from coval_bench.registries.metrics import METRIC_EXCLUSIONS
from tests.api.conftest import COVAL_ORG, EA_ORG, _make_db_url, bearer

_EXCLUDED_METRIC, _EXCLUDED_PAIRS = next(iter(METRIC_EXCLUSIONS.items()))
_EXCLUDED_PROVIDER, _EXCLUDED_MODEL = sorted(_EXCLUDED_PAIRS)[0]
_RETIRED_KEY, _CURRENT_KEY = next(iter(_RETIRED_BOARD_KEYS.items()))


@pytest.fixture(autouse=True)
def _empty_registry(postgresql: Any) -> None:
    """These tests own the registry tables; the seeded roster is not theirs."""
    conn = psycopg.connect(_make_db_url(postgresql))
    try:
        conn.execute("DELETE FROM benchmarks_v2.model_history")
        conn.execute("DELETE FROM benchmarks_v2.models")
        conn.execute("DELETE FROM benchmarks_v2.tags")
        conn.commit()
    finally:
        conn.close()


@pytest.fixture(autouse=True)
def _fake_provider_registry(monkeypatch: pytest.MonkeyPatch) -> None:
    """Bypass the SDK-heavy provider imports; the real resolver has its own test."""
    implemented = frozenset({"acme", _EXCLUDED_PROVIDER})
    monkeypatch.setattr(
        admin_models,
        "_implemented_providers",
        lambda modality: None if modality is Benchmark.S2S else implemented,
    )


_VOICES_JSON = [
    {"id": "voice-f", "gender": "female", "name": "Ada", "accent": None},
    {"id": "voice-m", "gender": "male", "name": None, "accent": None},
]


def _admin_headers() -> dict[str, str]:
    return bearer(sub="user_admin", org_id=COVAL_ORG, email="admin@coval.dev")


async def _exec(postgresql: Any, sql: LiteralString, params: tuple[Any, ...]) -> Any:
    aconn = await psycopg.AsyncConnection.connect(_make_db_url(postgresql), autocommit=True)
    try:
        cur = await aconn.execute(sql, params)
        return (await cur.fetchone()) if cur.description else None
    finally:
        await aconn.close()


async def _seed_tag(postgresql: Any, value: str, category: str) -> None:
    await _exec(
        postgresql,
        "INSERT INTO benchmarks_v2.tags (value, category, label) VALUES (%s, %s, %s)",
        (value, category, value.capitalize()),
    )


async def _seed_model(postgresql: Any, **overrides: Any) -> int:
    fields: dict[str, Any] = {
        "modality": "STT",
        "provider": "acme",
        "model": "stt-1",
        "voice": None,
        "voices": Jsonb([]),
        "region": None,
        "collected": True,
        "visibility": "partner",
        "tags": (),
    }
    fields.update(overrides)
    tags = fields.pop("tags")
    row = await _exec(
        postgresql,
        """
        INSERT INTO benchmarks_v2.models
            (modality, provider, model, voice, voices, region, collected, visibility,
             updated_by_user_id, updated_by_email)
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, 'user_seed', 'seed@coval.dev')
        RETURNING id
        """,
        (
            fields["modality"],
            fields["provider"],
            fields["model"],
            fields["voice"],
            fields["voices"],
            fields["region"],
            fields["collected"],
            fields["visibility"],
        ),
    )
    model_id = int(row[0])
    for tag in tags:
        await _exec(
            postgresql,
            "INSERT INTO benchmarks_v2.model_tags (model_id, tag) VALUES (%s, %s)",
            (model_id, tag),
        )
    return model_id


async def _seed_history(
    postgresql: Any, model_id: int, *, old: dict[str, Any] | None, new: dict[str, Any]
) -> None:
    await _exec(
        postgresql,
        """
        INSERT INTO benchmarks_v2.model_history
            (model_id, modality, provider, model, old, new, changed_by_user_id)
        VALUES (%s, 'STT', 'acme', 'stt-1', %s, %s, 'user_seed')
        """,
        (model_id, None if old is None else Jsonb(old), Jsonb(new)),
    )


async def test_admin_reads_require_a_token(client: AsyncClient) -> None:
    response = await client.get("/v1/admin/models")
    assert response.status_code == 401
    assert response.headers["WWW-Authenticate"] == "Bearer"


async def test_admin_reads_reject_partner_orgs(client: AsyncClient) -> None:
    headers = bearer(sub="user_partner", org_id=EA_ORG)
    assert (await client.get("/v1/admin/models", headers=headers)).status_code == 403


async def test_empty_registry_reads_as_empty(client: AsyncClient) -> None:
    response = await client.get("/v1/admin/models", headers=_admin_headers())
    assert response.status_code == 200
    assert response.json() == {"models": []}
    assert response.headers["Cache-Control"] == "private, no-store"
    assert "Authorization" in response.headers["Vary"]

    response = await client.get("/v1/tags")
    assert response.status_code == 200
    assert response.json() == {"tags": []}


async def test_models_list_state_tags_and_history(client: AsyncClient, postgresql: Any) -> None:
    await _seed_tag(postgresql, "streaming", "features")
    await _seed_tag(postgresql, "vad", "features")
    first = await _seed_model(
        postgresql,
        modality="TTS",
        model="tts-1",
        voice="voice-f",
        voices=Jsonb(_VOICES_JSON),
        region="eu",
        tags=("vad", "streaming"),
    )
    second = await _seed_model(postgresql, model="stt-2", collected=False)
    await _seed_history(postgresql, first, old=None, new={"published": False})
    await _seed_history(postgresql, first, old={"published": False}, new={"published": True})

    response = await client.get("/v1/admin/models", headers=_admin_headers())
    assert response.status_code == 200
    models = response.json()["models"]
    assert [entry["id"] for entry in models] == [first, second]

    tts = models[0]
    assert (tts["modality"], tts["model"], tts["voice"]) == ("TTS", "tts-1", "voice-f")
    assert (tts["source"], tts["licensing"], tts["region"]) == ("official-api", "proprietary", "eu")
    assert (tts["collected"], tts["published"], tts["arena_enabled"]) == (True, False, True)
    assert tts["voices"] == _VOICES_JSON
    assert tts["tags"] == ["streaming", "vad"]
    assert tts["updated_by_user_id"] == "user_seed"

    newest, oldest = tts["history"]
    assert (newest["old"], newest["new"]) == ({"published": False}, {"published": True})
    assert (oldest["old"], oldest["new"]) == (None, {"published": False})
    assert newest["changed_by_user_id"] == "user_seed"
    assert newest["changed_by_org_id"] is None

    assert models[1]["history"] == []
    assert models[1]["collected"] is False


async def test_the_tag_vocabulary_is_public(client: AsyncClient, postgresql: Any) -> None:
    await _seed_tag(postgresql, "vad", "features")
    await _seed_tag(postgresql, "streaming", "features")

    response = await client.get("/v1/tags")
    assert response.status_code == 200
    assert response.json() == {
        "tags": [
            {"value": "streaming", "category": "features", "label": "Streaming"},
            {"value": "vad", "category": "features", "label": "Vad"},
        ]
    }


async def test_a_tag_added_through_the_api_reaches_the_catalogue(
    client: AsyncClient, postgresql: Any
) -> None:
    """A tag no Python file names still reaches the catalogue, labelled by its row."""
    response = await client.post(
        "/v1/tags",
        json={"value": "turbo-mode", "category": "features", "label": "Turbo mode"},
        headers=_admin_headers(),
    )
    assert response.status_code == 201
    await _seed_tag(postgresql, "keyterm-biasing", "features")
    await _seed_model(
        postgresql,
        provider="acme",
        model="stt-tagged",
        visibility="public",
        tags=("turbo-mode", "keyterm-biasing"),
    )

    entry = next(
        e for e in (await client.get("/v1/providers")).json()["stt"] if e["provider"] == "acme"
    )
    tags = {(t["category"], t["value"]): t["label"] for t in entry["models"][0]["tags"]}
    assert tags[("features", "turbo-mode")] == "Turbo mode"
    assert tags[("features", "keyterm-biasing")] == "Keyterm-biasing"


def _create_body(**overrides: Any) -> dict[str, Any]:
    body: dict[str, Any] = {"modality": "STT", "provider": "acme", "model": "stt-new"}
    body.update(overrides)
    return body


async def _post_model(client: AsyncClient, **overrides: Any) -> Any:
    return await client.post(
        "/v1/admin/models", json=_create_body(**overrides), headers=_admin_headers()
    )


def test_the_real_provider_registries_resolve() -> None:
    stt = _real_implemented(Benchmark.STT)
    tts = _real_implemented(Benchmark.TTS)
    assert stt is not None and "deepgram" in stt
    # Optional-SDK providers resolve even where their extras are not installed.
    assert tts is not None and "google" in tts
    assert _real_implemented(Benchmark.S2S) is None


async def test_a_model_can_be_made_coval_only_and_the_old_flag_still_publishes_it(
    client: AsyncClient,
) -> None:
    created = (await _post_model(client, visibility="coval")).json()
    assert (created["visibility"], created["published"]) == ("coval", False)

    unchanged = await _patch(client, created["id"], created["updated_at"], {"published": False})
    assert unchanged.json()["model"]["visibility"] == "coval"

    stamp = unchanged.json()["model"]["updated_at"]
    published = await _patch(client, created["id"], stamp, {"published": True})
    assert published.json()["model"]["visibility"] == "public"


async def test_create_defaults_to_hidden(client: AsyncClient) -> None:
    response = await _post_model(client)
    assert response.status_code == 201
    created = response.json()
    assert (created["collected"], created["published"]) == (True, False)
    assert (created["source"], created["licensing"]) == ("official-api", "proprietary")
    assert created["updated_by_user_id"] == "user_admin"
    assert created["updated_by_email"] == "admin@coval.dev"

    (change,) = created["history"]  # the creation entry rides the POST response
    assert change["old"] is None
    assert change["new"]["model"] == "stt-new"

    listed = (await client.get("/v1/admin/models", headers=_admin_headers())).json()["models"]
    assert [entry["id"] for entry in listed] == [created["id"]]
    (change,) = listed[0]["history"]
    assert change["old"] is None
    assert change["new"]["model"] == "stt-new"
    assert change["changed_by_user_id"] == "user_admin"
    assert change["changed_by_org_id"] is None


async def test_create_requires_a_coval_token(client: AsyncClient) -> None:
    assert (await client.post("/v1/admin/models", json=_create_body())).status_code == 401
    partner = bearer(sub="user_partner", org_id=EA_ORG)
    response = await client.post("/v1/admin/models", json=_create_body(), headers=partner)
    assert response.status_code == 403


async def test_create_rejects_duplicates_and_bad_input(client: AsyncClient) -> None:
    assert (await _post_model(client)).status_code == 201
    assert (await _post_model(client)).status_code == 409
    assert (await _post_model(client, provider="nope")).status_code == 422
    assert (await _post_model(client, model="tagged", tags=["mystery"])).status_code == 422


async def test_a_stopped_model_may_name_a_dead_provider(client: AsyncClient) -> None:
    """History rows for providers whose code is gone stay importable, never collectable."""
    created = await _post_model(client, provider="gone", collected=False, visibility="partner")
    assert created.status_code == 201
    body = created.json()
    revive = await _patch(client, body["id"], f'"{body["updated_at"]}"', {"collected": True})
    assert revive.status_code == 422


async def test_collected_and_the_two_part_switches_are_set_apart(client: AsyncClient) -> None:
    created = (await _post_model(client, latency=False, quality=None)).json()
    assert (created["collected"], created["latency"], created["quality"]) == (True, False, True)

    off = await _patch(client, created["id"], created["updated_at"], {"collected": False})
    model = off.json()["model"]
    assert (model["collected"], model["latency"], model["quality"]) == (False, False, True)


async def test_create_s2s_skips_the_provider_check(client: AsyncClient) -> None:
    response = await _post_model(
        client, modality="S2S", provider="anyone", model="s2s-1", architecture="speech-to-speech"
    )
    assert response.status_code == 201


async def test_collected_tts_needs_a_voice(client: AsyncClient) -> None:
    assert (await _post_model(client, modality="TTS", model="tts-1")).status_code == 422
    ok = await _post_model(client, modality="TTS", model="tts-1", voice="v")
    assert ok.status_code == 201
    paused = await _post_model(client, modality="TTS", model="tts-2", collected=False)
    assert paused.status_code == 201


async def test_a_voice_pool_is_one_female_one_male(client: AsyncClient) -> None:
    lopsided = [{"id": "a", "gender": "female"}, {"id": "b", "gender": "female"}]
    response = await _post_model(client, modality="TTS", model="tts-1", voices=lopsided)
    assert response.status_code == 422
    shared_id = [{"id": "a", "gender": "female"}, {"id": "a", "gender": "male"}]
    response = await _post_model(client, modality="TTS", model="tts-1", voices=shared_id)
    assert response.status_code == 422
    paired = [{"id": "a", "gender": "female"}, {"id": "b", "gender": "male"}]
    response = await _post_model(client, modality="TTS", model="tts-1", voices=paired)
    assert response.status_code == 201


async def test_voices_are_tts_only(client: AsyncClient) -> None:
    assert (await _post_model(client, voice="v")).status_code == 422
    s2s = await _post_model(
        client,
        modality="S2S",
        provider="anyone",
        model="s2s-1",
        architecture="speech-to-speech",
        voice="v",
    )
    assert s2s.status_code == 422
    pool = [{"id": "a", "gender": "female"}, {"id": "b", "gender": "male"}]
    assert (await _post_model(client, voices=pool)).status_code == 422


async def test_empty_strings_are_rejected_before_the_database(client: AsyncClient) -> None:
    assert (await _post_model(client, modality="TTS", voice="")).status_code == 422
    assert (await _post_model(client, creator="")).status_code == 422
    created = (await _post_model(client)).json()
    response = await _patch(client, created["id"], created["updated_at"], {"voice": ""})
    assert response.status_code == 422
    body = {"value": "", "category": "features", "label": "Streaming"}
    admin = _admin_headers()
    assert (await client.post("/v1/tags", json=body, headers=admin)).status_code == 422
    body = {"value": "streaming", "category": "features", "label": ""}
    assert (await client.post("/v1/tags", json=body, headers=admin)).status_code == 422


async def _patch(
    client: AsyncClient, model_id: int, stamp: str | None, body: dict[str, Any]
) -> Any:
    headers = _admin_headers()
    if stamp is not None:
        headers["If-Match"] = stamp
    return await client.patch(f"/v1/admin/models/{model_id}", json=body, headers=headers)


async def test_patch_flips_state_and_records_history(client: AsyncClient) -> None:
    created = (await _post_model(client)).json()
    response = await _patch(client, created["id"], created["updated_at"], {"published": True})
    assert response.status_code == 200
    payload = response.json()
    assert payload["warnings"] == []
    assert payload["model"]["published"] is True
    assert payload["model"]["updated_at"] != created["updated_at"]
    newest = payload["model"]["history"][0]
    assert (newest["old"]["visibility"], newest["new"]["visibility"]) == ("partner", "public")


async def test_patch_requires_the_precondition_tag(client: AsyncClient) -> None:
    created = (await _post_model(client)).json()
    assert (await _patch(client, created["id"], None, {"published": True})).status_code == 428
    assert (await _patch(client, created["id"], "*", {})).status_code == 400
    # An unreadable or foreign tag matches nothing, same as a stale one.
    assert (await _patch(client, created["id"], "not-a-time", {})).status_code == 412
    assert (await _patch(client, created["id"], "2026-01-01T00:00:00", {})).status_code == 412


async def test_the_response_etag_round_trips(client: AsyncClient) -> None:
    response = await _post_model(client)
    etag = response.headers["ETag"]
    assert etag == f'"{response.json()["updated_at"]}"'
    patched = await _patch(client, response.json()["id"], etag, {"published": True})
    assert patched.status_code == 200
    assert patched.headers["ETag"] == f'"{patched.json()["model"]["updated_at"]}"'


async def test_patch_from_a_stale_stamp_is_412(client: AsyncClient) -> None:
    created = (await _post_model(client)).json()
    first = await _patch(client, created["id"], created["updated_at"], {"published": True})
    assert first.status_code == 200
    stale = await _patch(client, created["id"], created["updated_at"], {"collected": False})
    assert stale.status_code == 412


async def test_a_noop_patch_writes_no_history(client: AsyncClient) -> None:
    created = (await _post_model(client)).json()
    response = await _patch(client, created["id"], created["updated_at"], {"collected": True})
    assert response.status_code == 200
    assert len(response.json()["model"]["history"]) == 1  # the creation row only


async def test_patch_null_rules(client: AsyncClient) -> None:
    created = (await _post_model(client)).json()
    rejected = await _patch(client, created["id"], created["updated_at"], {"provider": None})
    assert rejected.status_code == 422
    allowed = await _patch(client, created["id"], created["updated_at"], {"creator": None})
    assert allowed.status_code == 200


async def test_a_color_is_stored_lowercase_and_reaches_the_catalogue(
    client: AsyncClient,
) -> None:
    """However it is typed, the row and the public roster say #rrggbb in lowercase."""
    created = (await _post_model(client, visibility="public", color="#1DB098")).json()
    assert created["color"] == "#1db098"
    assert created["history"][0]["new"]["color"] == "#1db098"

    public = (await client.get("/v1/providers")).json()
    (entry,) = [m for e in public["stt"] for m in e["models"] if e["provider"] == "acme"]
    assert entry["color"] == "#1db098"


async def test_patch_sets_and_clears_the_color_with_history(client: AsyncClient) -> None:
    created = (await _post_model(client)).json()
    assert created["color"] is None

    painted = await _patch(client, created["id"], created["updated_at"], {"color": "#FF8800"})
    assert painted.status_code == 200
    model = painted.json()["model"]
    assert model["color"] == "#ff8800"
    newest = model["history"][0]
    assert (newest["old"]["color"], newest["new"]["color"]) == (None, "#ff8800")

    # Null is a value here: the model goes back to the site's palette.
    cleared = await _patch(client, created["id"], model["updated_at"], {"color": None})
    assert cleared.status_code == 200
    model = cleared.json()["model"]
    assert model["color"] is None
    assert model["history"][0]["old"]["color"] == "#ff8800"
    assert len(model["history"]) == 3  # create, paint, clear


@pytest.mark.parametrize("color", ["1db098", "#1db09", "#1db0988", "#gggggg", "", "teal"])
async def test_a_color_is_six_hex_digits_or_nothing(client: AsyncClient, color: str) -> None:
    assert (await _post_model(client, color=color)).status_code == 422
    created = (await _post_model(client)).json()
    response = await _patch(client, created["id"], created["updated_at"], {"color": color})
    assert response.status_code == 422


async def test_display_name_is_set_cleared_and_reaches_the_catalogue(client: AsyncClient) -> None:
    created = (await _post_model(client, visibility="public", display_name="Acme One")).json()
    assert created["display_name"] == "Acme One"
    assert created["history"][0]["new"]["display_name"] == "Acme One"

    public = (await client.get("/v1/providers")).json()
    (entry,) = [m for e in public["stt"] for m in e["models"] if e["provider"] == "acme"]
    assert entry["display_name"] == "Acme One"

    # Null is a value here: the site goes back to labelling the model itself.
    cleared = await _patch(client, created["id"], created["updated_at"], {"display_name": None})
    assert cleared.status_code == 200
    model = cleared.json()["model"]
    assert model["display_name"] is None
    assert model["history"][0]["old"]["display_name"] == "Acme One"


async def test_a_price_is_set_listed_and_cleared(client: AsyncClient) -> None:
    created = (await _post_model(client)).json()
    assert created["price_usd"] is None

    priced = await _patch(client, created["id"], created["updated_at"], {"price_usd": 0.45})
    assert (priced.status_code, priced.json()["model"]["price_usd"]) == (200, 0.45)
    (listed,) = (await client.get("/v1/admin/models", headers=_admin_headers())).json()["models"]
    assert listed["price_usd"] == 0.45

    stamp = priced.json()["model"]["updated_at"]
    cleared = await _patch(client, created["id"], stamp, {"price_usd": None})
    assert (cleared.status_code, cleared.json()["model"]["price_usd"]) == (200, None)


async def test_an_empty_display_name_is_rejected(client: AsyncClient) -> None:
    assert (await _post_model(client, display_name="")).status_code == 422
    created = (await _post_model(client)).json()
    response = await _patch(client, created["id"], created["updated_at"], {"display_name": ""})
    assert response.status_code == 422


async def test_agent_kind_is_set_cleared_and_s2s_only(client: AsyncClient) -> None:
    created = (
        await _post_model(
            client,
            modality="S2S",
            provider="vapi",
            model="bank-pinned",
            architecture="cascaded",
            orchestration="platform",
        )
    ).json()
    assert (created["architecture"], created["orchestration"]) == ("cascaded", "platform")

    cleared = await _patch(client, created["id"], created["updated_at"], {"orchestration": None})
    assert cleared.status_code == 200
    assert cleared.json()["model"]["orchestration"] is None

    assert (await _post_model(client, architecture="cascaded")).status_code == 422
    unlabeled = await _post_model(client, modality="S2S", model="s2s-unlabeled")
    assert unlabeled.status_code == 422
    unset = await _patch(
        client, created["id"], cleared.json()["model"]["updated_at"], {"architecture": None}
    )
    assert unset.status_code == 422
    stt = (await _post_model(client)).json()
    response = await _patch(client, stt["id"], stt["updated_at"], {"orchestration": "harness"})
    assert response.status_code == 422


async def test_an_unknown_agent_kind_is_rejected(client: AsyncClient) -> None:
    response = await _post_model(client, modality="S2S", model="s2s-new", architecture="hybrid")
    assert response.status_code == 422


async def test_a_version_bump_moves_up_by_one_and_lands_in_history(client: AsyncClient) -> None:
    created = (await _post_model(client)).json()
    assert created["version"] == 1

    for wrong in (1, 3):
        skipped = await _patch(client, created["id"], created["updated_at"], {"version": wrong})
        assert skipped.status_code == 422

    bumped = await _patch(client, created["id"], created["updated_at"], {"version": 2})
    assert bumped.status_code == 200
    model = bumped.json()["model"]
    assert model["version"] == 2
    assert (model["history"][0]["old"]["version"], model["history"][0]["new"]["version"]) == (1, 2)

    again = await _patch(client, created["id"], created["updated_at"], {"version": 2})
    assert again.status_code == 422


async def test_patch_unknown_model_is_404(client: AsyncClient) -> None:
    created = (await _post_model(client)).json()
    response = await _patch(client, created["id"] + 1, created["updated_at"], {})
    assert response.status_code == 404


async def test_patch_rename_collision_is_409(client: AsyncClient) -> None:
    first = (await _post_model(client, model="stt-1")).json()
    second = (await _post_model(client, model="stt-2")).json()
    response = await _patch(client, second["id"], second["updated_at"], {"model": "stt-1"})
    assert response.status_code == 409
    assert first["model"] == "stt-1"


async def test_a_rename_warns_about_code_references(client: AsyncClient) -> None:
    created = (await _post_model(client, provider=_EXCLUDED_PROVIDER, model=_EXCLUDED_MODEL)).json()
    response = await _patch(
        client, created["id"], created["updated_at"], {"model": f"{_EXCLUDED_MODEL}-renamed"}
    )
    assert response.status_code == 200
    warnings = response.json()["warnings"]
    assert any("METRIC_EXCLUSIONS" in warning for warning in warnings)


async def test_a_rename_warns_about_retired_board_keys(client: AsyncClient) -> None:
    provider, model = _CURRENT_KEY
    created = (
        await _post_model(
            client,
            modality="S2S",
            provider=provider,
            model=model,
            architecture="speech-to-speech",
        )
    ).json()
    response = await _patch(
        client, created["id"], created["updated_at"], {"model": _RETIRED_KEY[1]}
    )
    assert response.status_code == 200
    warnings = "\n".join(response.json()["warnings"])
    assert "no longer exists" in warnings
    if _RETIRED_KEY[0] == provider:
        assert "retired board key" in warnings


async def test_tag_creation_is_coval_gated(client: AsyncClient) -> None:
    body = {"value": "emotion-control", "category": "features", "label": "Emotion control"}
    assert (await client.post("/v1/tags", json=body)).status_code == 401
    partner = bearer(sub="user_partner", org_id=EA_ORG)
    assert (await client.post("/v1/tags", json=body, headers=partner)).status_code == 403

    created = await client.post("/v1/tags", json=body, headers=_admin_headers())
    assert created.status_code == 201
    assert created.json() == body
    assert (await client.post("/v1/tags", json=body, headers=_admin_headers())).status_code == 409
    assert (await client.get("/v1/tags")).json() == {"tags": [body]}


_LISTS = "gs://b/list.json"
_Lists = tuple[frozenset[str], frozenset[str]]


@pytest.fixture
def listed(app: FastAPI, monkeypatch: pytest.MonkeyPatch) -> dict[str, _Lists | None]:
    found: dict[str, _Lists | None] = {_LISTS: (frozenset({"anyone/s2s-1"}), frozenset())}
    app.state.settings = app.state.settings.model_copy(update={"listed_models_uri": _LISTS})
    monkeypatch.setattr(admin_models, "model_lists", lambda uri: found[uri])
    return found


async def test_an_s2s_model_on_the_lists_is_created(
    client: AsyncClient, listed: dict[str, _Lists | None]
) -> None:
    assert (await _post_s2s(client)).status_code == 201


async def test_an_s2s_model_off_the_lists_is_refused(
    client: AsyncClient, listed: dict[str, _Lists | None]
) -> None:
    response = await _post_model(
        client, modality="S2S", provider="anyone", model="s2s-typo", architecture="speech-to-speech"
    )
    assert response.status_code == 422
    assert "anyone/s2s-typo is not in" in response.json()["detail"]


async def test_an_s2s_model_on_both_lists_is_refused(
    client: AsyncClient, listed: dict[str, _Lists | None]
) -> None:
    listed[_LISTS] = (frozenset({"anyone/s2s-1"}), frozenset({"anyone/s2s-1"}))
    response = await _post_s2s(client)
    assert response.status_code == 422
    assert "in both" in response.json()["detail"]


async def test_unreadable_lists_refuse_an_s2s_model(
    client: AsyncClient, listed: dict[str, _Lists | None]
) -> None:
    listed[_LISTS] = None
    assert (await _post_s2s(client)).status_code == 503


async def test_the_lists_do_not_gate_platforms_or_other_modalities(
    client: AsyncClient, listed: dict[str, _Lists | None]
) -> None:
    platform = await _post_model(
        client,
        modality="S2S",
        provider="anyone",
        model="pinned",
        architecture="speech-to-speech",
        orchestration="platform",
    )
    assert platform.status_code == 201
    assert (await _post_model(client, model="stt-1")).status_code == 201


async def test_an_s2s_rename_must_stay_on_the_lists(
    client: AsyncClient, listed: dict[str, _Lists | None]
) -> None:
    created = (await _post_s2s(client)).json()
    renamed = await _patch(client, created["id"], created["updated_at"], {"model": "s2s-2"})
    assert renamed.status_code == 422
    listed[_LISTS] = (frozenset({"anyone/s2s-1"}), frozenset({"anyone/s2s-2"}))
    renamed = await _patch(client, created["id"], created["updated_at"], {"model": "s2s-2"})
    assert renamed.status_code == 200


async def test_a_platform_cannot_become_an_unlisted_s2s_model(
    client: AsyncClient, listed: dict[str, _Lists | None]
) -> None:
    created = (
        await _post_model(
            client,
            modality="S2S",
            provider="anyone",
            model="s2s-typo",
            architecture="speech-to-speech",
            orchestration="platform",
        )
    ).json()
    edited = await _patch(
        client, created["id"], created["updated_at"], {"orchestration": "harness"}
    )
    assert edited.status_code == 422


async def test_lists_that_hang_refuse_an_s2s_model(
    client: AsyncClient, listed: dict[str, _Lists | None], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(admin_models, "_LISTS_TIMEOUT_S", 0.01)
    monkeypatch.setattr(admin_models, "model_lists", lambda uri: time.sleep(0.2))
    assert (await _post_s2s(client)).status_code == 503


async def test_an_s2s_model_off_the_lists_can_still_be_edited(
    client: AsyncClient, listed: dict[str, _Lists | None]
) -> None:
    created = (await _post_s2s(client)).json()
    listed[_LISTS] = (frozenset(), frozenset())
    edited = await _patch(client, created["id"], created["updated_at"], {"collected": False})
    assert edited.status_code == 200


_SYNC_JOB = "projects/p/locations/r/jobs/s2s-sync"


@pytest.fixture
def sync_starts(app: FastAPI, monkeypatch: pytest.MonkeyPatch) -> list[str]:
    started: list[str] = []
    app.state.settings = app.state.settings.model_copy(update={"s2s_sync_job": _SYNC_JOB})

    def _start(job: str) -> bool:
        started.append(job)
        return True

    monkeypatch.setattr(admin_models, "start_s2s_sync", _start)
    return started


async def _post_s2s(client: AsyncClient, **overrides: Any) -> Any:
    return await _post_model(
        client,
        modality="S2S",
        provider="anyone",
        model="s2s-1",
        architecture="speech-to-speech",
        **overrides,
    )


async def test_creating_a_collected_s2s_model_starts_the_sync(
    client: AsyncClient, sync_starts: list[str]
) -> None:
    assert (await _post_s2s(client)).status_code == 201
    assert sync_starts == [_SYNC_JOB]


async def test_creating_an_uncollected_s2s_model_does_not(
    client: AsyncClient, sync_starts: list[str]
) -> None:
    assert (await _post_s2s(client, collected=False)).status_code == 201
    assert sync_starts == []


async def test_flipping_s2s_collected_starts_the_sync(
    client: AsyncClient, sync_starts: list[str]
) -> None:
    created = (await _post_s2s(client, collected=False)).json()
    response = await _patch(client, created["id"], created["updated_at"], {"collected": True})
    assert response.status_code == 200
    assert response.json()["warnings"] == []
    assert sync_starts == [_SYNC_JOB]


async def test_other_edits_do_not_start_the_sync(
    client: AsyncClient, sync_starts: list[str]
) -> None:
    s2s = (await _post_s2s(client)).json()
    stt = (await _post_model(client)).json()
    sync_starts.clear()
    published = (await _patch(client, s2s["id"], s2s["updated_at"], {"published": True})).json()
    stamp = published["model"]["updated_at"]
    await _patch(client, s2s["id"], stamp, {"model": "s2s-renamed"})
    await _patch(client, stt["id"], stt["updated_at"], {"collected": False})
    assert sync_starts == []


async def test_a_sync_that_cannot_start_is_a_warning(
    client: AsyncClient, sync_starts: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    created = (await _post_s2s(client)).json()
    monkeypatch.setattr(admin_models, "start_s2s_sync", lambda job: False)
    response = await _patch(client, created["id"], created["updated_at"], {"collected": False})
    assert response.status_code == 200
    assert response.json()["warnings"] == [admin_models._SYNC_NOT_STARTED]


async def test_a_sync_that_hangs_is_a_warning(
    client: AsyncClient, sync_starts: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    created = (await _post_s2s(client)).json()
    monkeypatch.setattr(admin_models, "_SYNC_START_TIMEOUT_S", 0.01)

    def _hang(job: str) -> bool:
        time.sleep(0.2)
        return True

    monkeypatch.setattr(admin_models, "start_s2s_sync", _hang)
    response = await _patch(client, created["id"], created["updated_at"], {"collected": False})
    assert response.status_code == 200
    assert response.json()["warnings"] == [admin_models._SYNC_NOT_STARTED]


async def test_the_job_name_is_trimmed(
    client: AsyncClient, app: FastAPI, sync_starts: list[str]
) -> None:
    app.state.settings = app.state.settings.model_copy(update={"s2s_sync_job": f" {_SYNC_JOB}\n"})
    assert (await _post_s2s(client)).status_code == 201
    assert sync_starts == [_SYNC_JOB]
