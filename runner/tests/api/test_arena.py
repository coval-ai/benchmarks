# Copyright 2026 The Coval Benchmarks Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for the Voice Arena endpoints (GET/POST /v1/arena/*)."""

from __future__ import annotations

import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import psycopg
import pytest
from fastapi import FastAPI
from httpx import AsyncClient

from coval_bench.arena.moderation import ModerationResult
from coval_bench.arena.pairing import active_tts_models
from coval_bench.arena.prompts import EXAMPLE_PROMPTS
from coval_bench.providers.base import TTSResult
from coval_bench.registries import Benchmark, RegisteredModel
from tests.api.conftest import ARENA_LABELER_KEY, _make_db_url, add_models
from tests.roster import TEST_ROSTER

_LABELER_HEADERS = {"X-Labeler-Key": ARENA_LABELER_KEY}


async def _apply_arena_schema(dsn: str) -> None:
    """Create the arena tables read by the endpoints.

    Mirrors migrations 20260615_0007 and 20260810_0016 by hand — this fixture does
    not run the migration chain, so a schema change has to be repeated here.
    """
    aconn = await psycopg.AsyncConnection.connect(dsn, autocommit=True)
    try:
        await aconn.execute("CREATE SCHEMA IF NOT EXISTS arena")
        await aconn.execute("""
            CREATE TABLE IF NOT EXISTS arena.battles (
                id          UUID PRIMARY KEY DEFAULT gen_random_uuid(),
                provider_a  TEXT NOT NULL,
                model_a     TEXT NOT NULL,
                provider_b  TEXT NOT NULL,
                model_b     TEXT NOT NULL,
                domain      TEXT,
                prompt_text TEXT NOT NULL,
                audio_a_url TEXT NOT NULL,
                audio_b_url TEXT NOT NULL,
                voice_a     TEXT,
                voice_b     TEXT,
                gender      TEXT CHECK (gender IN ('female', 'male')),
                created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
            )
        """)
        await aconn.execute("""
            CREATE TABLE IF NOT EXISTS arena.votes (
                id         UUID PRIMARY KEY DEFAULT gen_random_uuid(),
                battle_id  UUID NOT NULL REFERENCES arena.battles(id),
                outcome    TEXT NOT NULL CHECK (outcome IN ('A_WIN','B_WIN','TIE')),
                voter_type TEXT NOT NULL CHECK (voter_type IN ('labeler','external')),
                voter_id   TEXT NOT NULL,
                created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
                updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
                UNIQUE (battle_id, voter_id)
            )
        """)
        await aconn.execute("""
            CREATE OR REPLACE FUNCTION arena.set_updated_at() RETURNS trigger AS $$
            BEGIN
                NEW.updated_at := now();
                RETURN NEW;
            END;
            $$ LANGUAGE plpgsql
        """)
        await aconn.execute("DROP TRIGGER IF EXISTS votes_set_updated_at ON arena.votes")
        await aconn.execute("""
            CREATE TRIGGER votes_set_updated_at
                BEFORE UPDATE ON arena.votes
                FOR EACH ROW
                EXECUTE FUNCTION arena.set_updated_at()
        """)
        await aconn.execute("""
            CREATE TABLE IF NOT EXISTS arena.leaderboard_snapshots (
                id                  UUID PRIMARY KEY DEFAULT gen_random_uuid(),
                computed_at         TIMESTAMPTZ NOT NULL DEFAULT now(),
                metric_name         TEXT NOT NULL,
                methodology_version TEXT NOT NULL,
                domain              TEXT NOT NULL DEFAULT 'all',
                provider            TEXT NOT NULL,
                model               TEXT NOT NULL,
                rating_elo          NUMERIC NOT NULL,
                rating_bt           NUMERIC NOT NULL,
                ci_low              NUMERIC,
                ci_high             NUMERIC,
                ci_half_width       NUMERIC,
                votes_total         INTEGER NOT NULL,
                wins                NUMERIC NOT NULL,
                losses              NUMERIC NOT NULL,
                ties                NUMERIC NOT NULL,
                status              TEXT NOT NULL
            )
        """)
    finally:
        await aconn.close()


async def _insert_battle(postgresql: Any, **kwargs: Any) -> str:
    """Insert a battle row and return its id as a string."""
    dsn = _make_db_url(postgresql)
    aconn = await psycopg.AsyncConnection.connect(dsn, autocommit=True)
    try:
        defaults: dict[str, Any] = {
            "provider_a": "elevenlabs",
            "model_a": "eleven_multilingual_v2",
            "provider_b": "cartesia",
            "model_b": "sonic-3",
            "domain": "support",
            "prompt_text": "Tell me about your refund policy.",
            "audio_a_url": "https://example.test/a.wav",
            "audio_b_url": "https://example.test/b.wav",
            # Gendered by default: that is what generation now writes, and only
            # gendered battles are served. Pass gender=None for a legacy row.
            "voice_a": None,
            "voice_b": None,
            "gender": "female",
        }
        defaults.update(kwargs)
        row = await aconn.execute(
            """
            INSERT INTO arena.battles
                (provider_a, model_a, provider_b, model_b, domain,
                 prompt_text, audio_a_url, audio_b_url, voice_a, voice_b, gender)
            VALUES
                (%(provider_a)s, %(model_a)s, %(provider_b)s, %(model_b)s, %(domain)s,
                 %(prompt_text)s, %(audio_a_url)s, %(audio_b_url)s,
                 %(voice_a)s, %(voice_b)s, %(gender)s)
            RETURNING id
            """,
            defaults,
        )
        result = await row.fetchone()
        assert result is not None
        return str(result[0])
    finally:
        await aconn.close()


async def _stored_voice_a(postgresql: Any, battle_id: str) -> str | None:
    """Read voice_a straight from the row, bypassing the API."""
    aconn = await psycopg.AsyncConnection.connect(_make_db_url(postgresql), autocommit=True)
    try:
        cur = await aconn.execute("SELECT voice_a FROM arena.battles WHERE id = %s", (battle_id,))
        row = await cur.fetchone()
        assert row is not None
        return str(row[0]) if row[0] is not None else None
    finally:
        await aconn.close()


async def _insert_snapshot(postgresql: Any, **kwargs: Any) -> None:
    """Insert a leaderboard_snapshots row."""
    dsn = _make_db_url(postgresql)
    aconn = await psycopg.AsyncConnection.connect(dsn, autocommit=True)
    try:
        defaults: dict[str, Any] = {
            "computed_at": datetime(2026, 6, 18, 12, 0, tzinfo=UTC),
            "metric_name": "naturalness",
            "methodology_version": "davidson-v1",
            "domain": "all",
            "provider": "elevenlabs",
            "model": "eleven_multilingual_v2",
            "rating_elo": 1500.0,
            "rating_bt": 0.0,
            "ci_low": 1450.0,
            "ci_high": 1550.0,
            "ci_half_width": 50.0,
            "votes_total": 10,
            "wins": 6,
            "losses": 4,
            "ties": 0,
            "status": "usable",
        }
        defaults.update(kwargs)
        await aconn.execute(
            """
            INSERT INTO arena.leaderboard_snapshots
                (computed_at, metric_name, methodology_version, domain, provider, model,
                 rating_elo, rating_bt, ci_low, ci_high, ci_half_width,
                 votes_total, wins, losses, ties, status)
            VALUES
                (%(computed_at)s, %(metric_name)s, %(methodology_version)s, %(domain)s,
                 %(provider)s, %(model)s, %(rating_elo)s, %(rating_bt)s, %(ci_low)s,
                 %(ci_high)s, %(ci_half_width)s, %(votes_total)s, %(wins)s, %(losses)s,
                 %(ties)s, %(status)s)
            """,
            defaults,
        )
    finally:
        await aconn.close()


async def test_get_battle_404_when_empty(client: AsyncClient, postgresql: Any) -> None:
    """No battles seeded -> 404."""
    await _apply_arena_schema(_make_db_url(postgresql))
    response = await client.get("/v1/arena/battle", headers=_LABELER_HEADERS)
    assert response.status_code == 404


async def test_example_prompt_served_from_bank(client: AsyncClient, postgresql: Any) -> None:
    """The example endpoint returns a bank prompt tagged with its source domain."""
    await _apply_arena_schema(_make_db_url(postgresql))
    response = await client.get("/v1/arena/example-prompt", headers=_LABELER_HEADERS)
    assert response.status_code == 200
    data = response.json()
    assert data["prompt"] in EXAMPLE_PROMPTS[data["domain"]]


async def test_example_prompt_honours_requested_domain(
    client: AsyncClient, postgresql: Any
) -> None:
    """?domain= draws from that bank only, so the prompt and its domain always agree."""
    await _apply_arena_schema(_make_db_url(postgresql))
    for domain in EXAMPLE_PROMPTS:
        response = await client.get(
            "/v1/arena/example-prompt",
            params={"domain": domain},
            headers=_LABELER_HEADERS,
        )
        assert response.status_code == 200
        data = response.json()
        assert data["domain"] == domain
        assert data["prompt"] in EXAMPLE_PROMPTS[domain]


async def test_example_prompt_rejects_unknown_domain(client: AsyncClient, postgresql: Any) -> None:
    """A domain outside the closed set is a 422, including the reserved "all" board key."""
    await _apply_arena_schema(_make_db_url(postgresql))
    for domain in ("all", "not-a-domain"):
        response = await client.get(
            "/v1/arena/example-prompt",
            params={"domain": domain},
            headers=_LABELER_HEADERS,
        )
        assert response.status_code == 422


async def test_example_prompt_hidden_without_labeler_key(
    client: AsyncClient, postgresql: Any
) -> None:
    """Unauthenticated callers get 404, indistinguishable from a missing route."""
    await _apply_arena_schema(_make_db_url(postgresql))
    response = await client.get("/v1/arena/example-prompt")
    assert response.status_code == 404


async def test_get_battle_is_blind(client: AsyncClient, postgresql: Any) -> None:
    """A served battle exposes only the blind fields, never provider/model identities."""
    await _apply_arena_schema(_make_db_url(postgresql))
    await _insert_battle(postgresql)

    response = await client.get("/v1/arena/battle", headers=_LABELER_HEADERS)
    assert response.status_code == 200
    data = response.json()
    assert set(data) == {"id", "prompt_text", "domain", "audio_a_url", "audio_b_url"}
    assert "provider_a" not in data
    assert "model_a" not in data
    assert data["domain"] == "support"


async def test_get_battle_domain_filter(client: AsyncClient, postgresql: Any) -> None:
    """?domain= serves only that domain's battles; without it every battle is eligible,
    including untagged (NULL-domain) ones."""
    await _apply_arena_schema(_make_db_url(postgresql))
    untagged_id = await _insert_battle(postgresql, domain=None)

    response = await client.get("/v1/arena/battle", headers=_LABELER_HEADERS)
    assert response.status_code == 200
    assert response.json()["id"] == untagged_id

    healthcare_id = await _insert_battle(postgresql, domain="healthcare")

    response = await client.get(
        "/v1/arena/battle", params={"domain": "healthcare"}, headers=_LABELER_HEADERS
    )
    assert response.status_code == 200
    assert response.json()["id"] == healthcare_id

    response = await client.get(
        "/v1/arena/battle", params={"domain": "sales"}, headers=_LABELER_HEADERS
    )
    assert response.status_code == 404


async def test_get_battle_rejects_unknown_domain(client: AsyncClient, postgresql: Any) -> None:
    """A domain outside the fixed list is rejected with 422."""
    await _apply_arena_schema(_make_db_url(postgresql))
    await _insert_battle(postgresql)
    response = await client.get(
        "/v1/arena/battle", params={"domain": "banking"}, headers=_LABELER_HEADERS
    )
    assert response.status_code == 422


async def test_get_battle_excludes_expired_clips(
    client: AsyncClient, app: FastAPI, postgresql: Any
) -> None:
    """With GCS storage, a battle older than the clip retention is not served."""
    await _apply_arena_schema(_make_db_url(postgresql))
    battle_id = await _insert_battle(postgresql)
    aconn = await psycopg.AsyncConnection.connect(_make_db_url(postgresql), autocommit=True)
    try:
        await aconn.execute(
            "UPDATE arena.battles SET created_at = now() - interval '31 days' WHERE id = %(id)s",
            {"id": battle_id},
        )
    finally:
        await aconn.close()
    app.state.settings = app.state.settings.model_copy(update={"arena_gcs_bucket": "b"})

    response = await client.get("/v1/arena/battle", headers=_LABELER_HEADERS)
    assert response.status_code == 404


async def test_get_battle_by_id(client: AsyncClient, postgresql: Any) -> None:
    """GET /arena/battle/{id} returns the matching battle."""
    await _apply_arena_schema(_make_db_url(postgresql))
    battle_id = await _insert_battle(postgresql)

    response = await client.get(f"/v1/arena/battle/{battle_id}", headers=_LABELER_HEADERS)
    assert response.status_code == 200
    assert response.json()["id"] == battle_id


async def test_get_battle_by_id_excludes_expired_clip(
    client: AsyncClient, app: FastAPI, postgresql: Any
) -> None:
    """With GCS storage, fetching a battle whose clip has expired returns 404."""
    await _apply_arena_schema(_make_db_url(postgresql))
    battle_id = await _insert_battle(postgresql)
    aconn = await psycopg.AsyncConnection.connect(_make_db_url(postgresql), autocommit=True)
    try:
        await aconn.execute(
            "UPDATE arena.battles SET created_at = now() - interval '31 days' WHERE id = %(id)s",
            {"id": battle_id},
        )
    finally:
        await aconn.close()
    app.state.settings = app.state.settings.model_copy(update={"arena_gcs_bucket": "b"})

    response = await client.get(f"/v1/arena/battle/{battle_id}", headers=_LABELER_HEADERS)
    assert response.status_code == 404


async def test_get_battle_by_id_unknown_returns_404(client: AsyncClient, postgresql: Any) -> None:
    """A well-formed but unknown UUID returns 404."""
    await _apply_arena_schema(_make_db_url(postgresql))
    response = await client.get(
        "/v1/arena/battle/00000000-0000-0000-0000-000000000000", headers=_LABELER_HEADERS
    )
    assert response.status_code == 404


async def test_get_battle_by_id_malformed_returns_422(client: AsyncClient, postgresql: Any) -> None:
    """A non-UUID id is rejected by validation with 422."""
    await _apply_arena_schema(_make_db_url(postgresql))
    response = await client.get("/v1/arena/battle/not-a-uuid", headers=_LABELER_HEADERS)
    assert response.status_code == 422


async def test_leaderboard_empty_when_no_snapshots(client: AsyncClient, postgresql: Any) -> None:
    """No snapshots -> 200 with empty entries and null computed_at."""
    await _apply_arena_schema(_make_db_url(postgresql))
    response = await client.get("/v1/arena/leaderboard", headers=_LABELER_HEADERS)
    assert response.status_code == 200
    data = response.json()
    assert data["metric"] == "naturalness"
    assert data["domain"] == "all"
    assert data["entries"] == []
    assert data["computed_at"] is None


async def test_leaderboard_returns_latest_board_sorted(
    client: AsyncClient, postgresql: Any
) -> None:
    """Only the most recent computed_at board is returned, sorted by rating_elo desc."""
    await _apply_arena_schema(_make_db_url(postgresql))
    stale = datetime(2026, 6, 17, 12, 0, tzinfo=UTC)
    latest = datetime(2026, 6, 18, 12, 0, tzinfo=UTC)

    # An older board that must be excluded.
    await _insert_snapshot(postgresql, computed_at=stale, provider="old", model="m", rating_elo=999)
    # The latest board: two models, inserted out of rank order.
    await _insert_snapshot(
        postgresql, computed_at=latest, provider="cartesia", model="sonic-3.5", rating_elo=1480
    )
    await _insert_snapshot(
        postgresql, computed_at=latest, provider="elevenlabs", model="v2", rating_elo=1520
    )

    response = await client.get("/v1/arena/leaderboard", headers=_LABELER_HEADERS)
    assert response.status_code == 200
    data = response.json()
    entries = data["entries"]
    assert len(entries) == 2
    assert [e["model"] for e in entries] == ["v2", "sonic-3.5"]
    assert data["methodology_version"] == "davidson-v1"


async def test_leaderboard_hides_retired_models(client: AsyncClient, postgresql: Any) -> None:
    """A board computed before a model was retired must not keep showing it."""
    await _apply_arena_schema(_make_db_url(postgresql))
    add_models(
        postgresql,
        RegisteredModel(
            benchmark=Benchmark.TTS,
            provider="cartesia",
            model="sonic-old",
            voice="v",
            collected=False,
            latency=True,
            quality=True,
            visibility="public",
        ),
    )
    computed = datetime(2026, 6, 18, 12, 0, tzinfo=UTC)
    await _insert_snapshot(
        postgresql, computed_at=computed, provider="cartesia", model="sonic-old", rating_elo=1520
    )
    await _insert_snapshot(
        postgresql, computed_at=computed, provider="cartesia", model="sonic-3.5", rating_elo=1480
    )

    response = await client.get("/v1/arena/leaderboard", headers=_LABELER_HEADERS)
    assert response.status_code == 200
    assert [e["model"] for e in response.json()["entries"]] == ["sonic-3.5"]


async def test_leaderboard_domain_filter(client: AsyncClient, postgresql: Any) -> None:
    """domain filter returns only that domain's board, excluding the global 'all' board."""
    await _apply_arena_schema(_make_db_url(postgresql))
    computed = datetime(2026, 6, 18, 12, 0, tzinfo=UTC)
    await _insert_snapshot(
        postgresql, computed_at=computed, domain="all", provider="elevenlabs", model="v2"
    )
    await _insert_snapshot(
        postgresql, computed_at=computed, domain="support", provider="cartesia", model="sonic-3.5"
    )

    support = await client.get(
        "/v1/arena/leaderboard", params={"domain": "support"}, headers=_LABELER_HEADERS
    )
    assert support.status_code == 200
    assert support.json()["domain"] == "support"
    assert [e["model"] for e in support.json()["entries"]] == ["sonic-3.5"]

    default = await client.get("/v1/arena/leaderboard", headers=_LABELER_HEADERS)
    assert [e["model"] for e in default.json()["entries"]] == ["v2"]


async def test_leaderboard_latest_is_scoped_per_metric(
    client: AsyncClient, postgresql: Any
) -> None:
    """The latest board is per metric: a metric computed earlier still returns its own rows."""
    await _apply_arena_schema(_make_db_url(postgresql))
    await _insert_snapshot(
        postgresql,
        computed_at=datetime(2026, 6, 18, 12, 0, tzinfo=UTC),
        metric_name="naturalness",
        provider="elevenlabs",
        model="v2",
    )
    await _insert_snapshot(
        postgresql,
        computed_at=datetime(2026, 6, 17, 12, 0, tzinfo=UTC),
        metric_name="clarity",
        provider="cartesia",
        model="sonic-3.5",
    )

    response = await client.get(
        "/v1/arena/leaderboard", params={"metric": "clarity"}, headers=_LABELER_HEADERS
    )
    assert response.status_code == 200
    data = response.json()
    assert data["metric"] == "clarity"
    assert [e["model"] for e in data["entries"]] == ["sonic-3.5"]


async def test_leaderboard_does_not_mix_methodology_versions(
    client: AsyncClient, postgresql: Any
) -> None:
    """Two methodology versions sharing computed_at must not merge into one board."""
    await _apply_arena_schema(_make_db_url(postgresql))
    shared = datetime(2026, 6, 18, 12, 0, tzinfo=UTC)
    await _insert_snapshot(
        postgresql,
        computed_at=shared,
        methodology_version="davidson-v1",
        provider="elevenlabs",
        model="v2",
    )
    await _insert_snapshot(
        postgresql,
        computed_at=shared,
        methodology_version="davidson-v2",
        provider="cartesia",
        model="sonic-3.5",
    )

    response = await client.get("/v1/arena/leaderboard", headers=_LABELER_HEADERS)
    assert response.status_code == 200
    data = response.json()
    # One board only: the tiebreaker picks davidson-v2, so v1's row is excluded.
    assert data["methodology_version"] == "davidson-v2"
    assert [e["model"] for e in data["entries"]] == ["sonic-3.5"]


async def test_locked_reads_are_404_without_key(client: AsyncClient, postgresql: Any) -> None:
    """Without a labeler key the reads/generate return 404 — indistinguishable from a route
    that does not exist. Data is present, proving the lock fires before any DB access."""
    await _apply_arena_schema(_make_db_url(postgresql))
    battle_id = await _insert_battle(postgresql)
    await _insert_snapshot(postgresql)

    assert (await client.get("/v1/arena/battle")).status_code == 404
    assert (await client.get(f"/v1/arena/battle/{battle_id}")).status_code == 404
    assert (await client.get("/v1/arena/leaderboard")).status_code == 404
    assert (await client.post("/v1/arena/battle", json={"prompt": "hi"})).status_code == 404


async def test_locked_reads_are_404_with_wrong_key(client: AsyncClient, postgresql: Any) -> None:
    """A non-matching key is treated like no key on every gated route: 404, never 403."""
    await _apply_arena_schema(_make_db_url(postgresql))
    battle_id = await _insert_battle(postgresql)
    await _insert_snapshot(postgresql)
    wrong = {"X-Labeler-Key": "not-the-key"}
    assert (await client.get("/v1/arena/battle", headers=wrong)).status_code == 404
    assert (await client.get(f"/v1/arena/battle/{battle_id}", headers=wrong)).status_code == 404
    assert (await client.get("/v1/arena/leaderboard", headers=wrong)).status_code == 404
    assert (
        await client.post("/v1/arena/battle", json={"prompt": "hi"}, headers=wrong)
    ).status_code == 404


async def _count_votes(postgresql: Any, battle_id: str) -> int:
    """Return the number of vote rows for a battle."""
    dsn = _make_db_url(postgresql)
    aconn = await psycopg.AsyncConnection.connect(dsn, autocommit=True)
    try:
        row = await aconn.execute(
            "SELECT count(*) FROM arena.votes WHERE battle_id = %s", (battle_id,)
        )
        result = await row.fetchone()
        assert result is not None
        return int(result[0])
    finally:
        await aconn.close()


async def test_vote_without_labeler_key_is_403(client: AsyncClient, postgresql: Any) -> None:
    """No labeler key -> 403 (external voting is not enabled)."""
    await _apply_arena_schema(_make_db_url(postgresql))
    battle_id = await _insert_battle(postgresql)
    response = await client.post(
        "/v1/arena/vote",
        json={"battle_id": battle_id, "outcome": "A_WIN", "voter_id": "ann-1"},
    )
    assert response.status_code == 403
    assert await _count_votes(postgresql, battle_id) == 0


async def test_vote_with_wrong_key_is_403(client: AsyncClient, postgresql: Any) -> None:
    """A non-matching labeler key -> 403."""
    await _apply_arena_schema(_make_db_url(postgresql))
    battle_id = await _insert_battle(postgresql)
    response = await client.post(
        "/v1/arena/vote",
        json={"battle_id": battle_id, "outcome": "A_WIN", "voter_id": "ann-1"},
        headers={"X-Labeler-Key": "not-the-key"},
    )
    assert response.status_code == 403


async def test_vote_records_a_labeler_vote(client: AsyncClient, postgresql: Any) -> None:
    """A valid labeler key persists the vote and stamps voter_type='labeler'."""
    await _apply_arena_schema(_make_db_url(postgresql))
    battle_id = await _insert_battle(postgresql)
    response = await client.post(
        "/v1/arena/vote",
        json={"battle_id": battle_id, "outcome": "A_WIN", "voter_id": "ann-1"},
        headers=_LABELER_HEADERS,
    )
    assert response.status_code == 201
    data = response.json()
    assert data["battle_id"] == battle_id
    assert data["outcome"] == "A_WIN"
    assert data["voter_type"] == "labeler"
    assert data["voter_id"] == "ann-1"
    assert await _count_votes(postgresql, battle_id) == 1


async def test_vote_body_cannot_override_voter_type(client: AsyncClient, postgresql: Any) -> None:
    """A voter_type smuggled into the body is ignored; the server always pins 'labeler'."""
    await _apply_arena_schema(_make_db_url(postgresql))
    battle_id = await _insert_battle(postgresql)
    response = await client.post(
        "/v1/arena/vote",
        json={
            "battle_id": battle_id,
            "outcome": "A_WIN",
            "voter_id": "ann-1",
            "voter_type": "external",
        },
        headers=_LABELER_HEADERS,
    )
    assert response.status_code == 201
    assert response.json()["voter_type"] == "labeler"


async def test_revote_updates_existing_row(client: AsyncClient, postgresql: Any) -> None:
    """The same voter re-voting a battle updates their row, never adds a second."""
    await _apply_arena_schema(_make_db_url(postgresql))
    battle_id = await _insert_battle(postgresql)
    first = await client.post(
        "/v1/arena/vote",
        json={"battle_id": battle_id, "outcome": "A_WIN", "voter_id": "ann-1"},
        headers=_LABELER_HEADERS,
    )
    second = await client.post(
        "/v1/arena/vote",
        json={"battle_id": battle_id, "outcome": "B_WIN", "voter_id": "ann-1"},
        headers=_LABELER_HEADERS,
    )
    assert first.status_code == 201
    assert second.status_code == 201
    # Same row (dedup), outcome overwritten.
    assert second.json()["id"] == first.json()["id"]
    assert second.json()["outcome"] == "B_WIN"
    assert await _count_votes(postgresql, battle_id) == 1


async def test_distinct_voters_create_separate_rows(client: AsyncClient, postgresql: Any) -> None:
    """Dedup is per-identity, not per-battle: two voter_ids on one battle keep both rows."""
    await _apply_arena_schema(_make_db_url(postgresql))
    battle_id = await _insert_battle(postgresql)
    for voter_id in ("ann-1", "ann-2"):
        response = await client.post(
            "/v1/arena/vote",
            json={"battle_id": battle_id, "outcome": "A_WIN", "voter_id": voter_id},
            headers=_LABELER_HEADERS,
        )
        assert response.status_code == 201
    assert await _count_votes(postgresql, battle_id) == 2


async def test_empty_voter_id_is_accepted(client: AsyncClient, postgresql: Any) -> None:
    """Pins current MVP behavior: voter_id is not validated, so an empty string is accepted."""
    await _apply_arena_schema(_make_db_url(postgresql))
    battle_id = await _insert_battle(postgresql)
    response = await client.post(
        "/v1/arena/vote",
        json={"battle_id": battle_id, "outcome": "A_WIN", "voter_id": ""},
        headers=_LABELER_HEADERS,
    )
    assert response.status_code == 201
    assert response.json()["voter_id"] == ""


async def test_vote_on_unknown_battle_is_404(client: AsyncClient, postgresql: Any) -> None:
    """A valid key but a battle id that does not exist -> 404."""
    await _apply_arena_schema(_make_db_url(postgresql))
    response = await client.post(
        "/v1/arena/vote",
        json={
            "battle_id": "00000000-0000-0000-0000-000000000000",
            "outcome": "A_WIN",
            "voter_id": "ann-1",
        },
        headers=_LABELER_HEADERS,
    )
    assert response.status_code == 404


async def test_vote_with_invalid_outcome_is_422(client: AsyncClient, postgresql: Any) -> None:
    """An outcome outside the allowed set fails request validation with 422."""
    await _apply_arena_schema(_make_db_url(postgresql))
    battle_id = await _insert_battle(postgresql)
    response = await client.post(
        "/v1/arena/vote",
        json={"battle_id": battle_id, "outcome": "MAYBE", "voter_id": "ann-1"},
        headers=_LABELER_HEADERS,
    )
    assert response.status_code == 422


def _fake_tts_providers(fail_models: set[str]) -> dict[str, type]:
    """A fake TTS_PROVIDERS map: every roster provider returns a stub WAV path.

    Models named in *fail_models* return an error instead, to drive the failure path.
    """

    class _FakeTTS:
        def __init__(self, settings: Any, model: str, voice: str) -> None:
            self.model = model

        async def synthesize(self, text: str) -> TTSResult:
            if self.model in fail_models:
                return TTSResult(
                    provider="fake",
                    model=self.model,
                    voice="v",
                    ttfa_ms=None,
                    audio_path=None,
                    error="boom",
                )
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as handle:
                path = Path(handle.name)
            return TTSResult(
                provider="fake",
                model=self.model,
                voice="v",
                ttfa_ms=1.0,
                audio_path=path,
                error=None,
            )

    return {m.provider: _FakeTTS for m in active_tts_models(TEST_ROSTER)}


async def test_create_battle_returns_blind_battle(
    client: AsyncClient, postgresql: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """POST /arena/battle synthesizes a pair and returns a blind battle (201)."""
    await _apply_arena_schema(_make_db_url(postgresql))
    monkeypatch.setattr("coval_bench.arena.generate.TTS_PROVIDERS", _fake_tts_providers(set()))
    monkeypatch.setattr(
        "coval_bench.arena.generate.store_clip", lambda settings, src: f"clips/{src.name}"
    )

    response = await client.post(
        "/v1/arena/battle",
        json={"prompt": "Your appointment is confirmed.", "domain": "customer-service"},
        headers=_LABELER_HEADERS,
    )

    assert response.status_code == 201
    data = response.json()
    assert set(data) == {"id", "prompt_text", "domain", "audio_a_url", "audio_b_url"}
    assert "provider_a" not in data
    assert "model_a" not in data
    assert data["prompt_text"] == "Your appointment is confirmed."
    assert data["domain"] == "customer-service"
    assert data["audio_a_url"].startswith("/clips/")


async def test_create_battle_rejects_empty_prompt(client: AsyncClient, postgresql: Any) -> None:
    """A blank prompt is rejected with 422 — no synthesis attempted."""
    await _apply_arena_schema(_make_db_url(postgresql))
    response = await client.post(
        "/v1/arena/battle", json={"prompt": "   ", "domain": "other"}, headers=_LABELER_HEADERS
    )
    assert response.status_code == 422


async def test_create_battle_rejects_bad_domain(client: AsyncClient, postgresql: Any) -> None:
    """An unknown or reserved ('all') domain is rejected with 422."""
    await _apply_arena_schema(_make_db_url(postgresql))
    for payload in (
        {"prompt": "hello", "domain": "banking"},
        {"prompt": "hello", "domain": "all"},
    ):
        response = await client.post("/v1/arena/battle", json=payload, headers=_LABELER_HEADERS)
        assert response.status_code == 422, payload


async def test_create_battle_502_when_synthesis_fails(
    client: AsyncClient, postgresql: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """If synthesis fails, no battle is persisted and the endpoint returns 502."""
    await _apply_arena_schema(_make_db_url(postgresql))
    every_model = {m.model for m in active_tts_models(TEST_ROSTER)}
    monkeypatch.setattr(
        "coval_bench.arena.generate.TTS_PROVIDERS", _fake_tts_providers(every_model)
    )
    monkeypatch.setattr(
        "coval_bench.arena.generate.store_clip", lambda settings, src: "clips/x.wav"
    )

    response = await client.post(
        "/v1/arena/battle", json={"prompt": "hello", "domain": "other"}, headers=_LABELER_HEADERS
    )
    assert response.status_code == 502


async def test_reveal_without_labeler_key_is_403(client: AsyncClient, postgresql: Any) -> None:
    """No labeler key -> 403, identities never returned."""
    await _apply_arena_schema(_make_db_url(postgresql))
    battle_id = await _insert_battle(postgresql)
    response = await client.get(f"/v1/arena/battle/{battle_id}/reveal?voter_id=ann-1")
    assert response.status_code == 403


async def test_reveal_before_vote_is_409(client: AsyncClient, postgresql: Any) -> None:
    """A battle with no vote yet cannot be revealed."""
    await _apply_arena_schema(_make_db_url(postgresql))
    battle_id = await _insert_battle(postgresql)
    response = await client.get(
        f"/v1/arena/battle/{battle_id}/reveal?voter_id=ann-1", headers=_LABELER_HEADERS
    )
    assert response.status_code == 409


async def test_reveal_unknown_battle_is_404(client: AsyncClient, postgresql: Any) -> None:
    """A well-formed but unknown battle id returns 404."""
    await _apply_arena_schema(_make_db_url(postgresql))
    response = await client.get(
        "/v1/arena/battle/00000000-0000-0000-0000-000000000000/reveal?voter_id=ann-1",
        headers=_LABELER_HEADERS,
    )
    assert response.status_code == 404


async def test_reveal_after_vote_returns_identities(client: AsyncClient, postgresql: Any) -> None:
    """Once this voter has voted, reveal returns both sides' provider/model."""
    await _apply_arena_schema(_make_db_url(postgresql))
    battle_id = await _insert_battle(postgresql)
    await client.post(
        "/v1/arena/vote",
        json={"battle_id": battle_id, "outcome": "A_WIN", "voter_id": "ann-1"},
        headers=_LABELER_HEADERS,
    )
    response = await client.get(
        f"/v1/arena/battle/{battle_id}/reveal?voter_id=ann-1", headers=_LABELER_HEADERS
    )
    assert response.status_code == 200
    data = response.json()
    assert data["a"]["provider"] == "elevenlabs"
    assert data["a"]["model"] == "eleven_multilingual_v2"
    assert data["b"]["provider"] == "cartesia"
    assert data["b"]["model"] == "sonic-3"


async def test_reveal_requires_the_requesting_voters_own_vote(
    client: AsyncClient, postgresql: Any
) -> None:
    """A labeler who has not voted on this battle cannot reveal it, even if others have."""
    await _apply_arena_schema(_make_db_url(postgresql))
    battle_id = await _insert_battle(postgresql)
    await client.post(
        "/v1/arena/vote",
        json={"battle_id": battle_id, "outcome": "A_WIN", "voter_id": "ann-1"},
        headers=_LABELER_HEADERS,
    )
    response = await client.get(
        f"/v1/arena/battle/{battle_id}/reveal?voter_id=ann-2", headers=_LABELER_HEADERS
    )
    assert response.status_code == 409


async def test_create_battle_rejects_personal_data(
    client: AsyncClient, postgresql: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A prompt carrying a payment card is rejected before anything is spent."""
    await _apply_arena_schema(_make_db_url(postgresql))

    async def _no_synth(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("generate_battle must not run for a rejected prompt")

    monkeypatch.setattr("coval_bench.api.routers.arena.generate_battle", _no_synth)

    response = await client.post(
        "/v1/arena/battle",
        json={"prompt": "Read back 4242 4242 4242 4242 please.", "domain": "other"},
        headers=_LABELER_HEADERS,
    )
    assert response.status_code == 422


async def test_create_battle_rejects_flagged_prompt(
    client: AsyncClient, postgresql: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A prompt the moderation API flags is rejected, and synthesis never runs."""
    await _apply_arena_schema(_make_db_url(postgresql))

    async def _flagged(*args: Any, **kwargs: Any) -> ModerationResult:
        return ModerationResult(flagged=True, available=True, scores={"hate": 0.97})

    async def _no_synth(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("generate_battle must not run for a flagged prompt")

    monkeypatch.setattr("coval_bench.api.routers.arena.moderation_verdict", _flagged)
    monkeypatch.setattr("coval_bench.api.routers.arena.generate_battle", _no_synth)

    response = await client.post(
        "/v1/arena/battle",
        json={"prompt": "something vile", "domain": "other"},
        headers=_LABELER_HEADERS,
    )
    assert response.status_code == 422


async def test_create_battle_503_when_moderation_unavailable(
    client: AsyncClient, postgresql: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fail closed by default: an unreachable moderator blocks synthesis with 503."""
    await _apply_arena_schema(_make_db_url(postgresql))

    async def _unavailable(*args: Any, **kwargs: Any) -> ModerationResult:
        return ModerationResult(flagged=False, available=False)

    async def _no_synth(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("generate_battle must not run while moderation is down")

    monkeypatch.setattr("coval_bench.api.routers.arena.moderation_verdict", _unavailable)
    monkeypatch.setattr("coval_bench.api.routers.arena.generate_battle", _no_synth)

    response = await client.post(
        "/v1/arena/battle", json={"prompt": "hello", "domain": "other"}, headers=_LABELER_HEADERS
    )
    assert response.status_code == 503


async def test_create_battle_proceeds_when_configured_to_fail_open(
    client: AsyncClient, app: FastAPI, postgresql: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With fail-closed disabled, an outage trades safety for availability."""
    await _apply_arena_schema(_make_db_url(postgresql))
    app.state.settings = app.state.settings.model_copy(
        update={"arena_moderation_fail_closed": False}
    )
    monkeypatch.setattr("coval_bench.arena.generate.TTS_PROVIDERS", _fake_tts_providers(set()))
    monkeypatch.setattr(
        "coval_bench.arena.audio_store.store_clip", lambda *a, **k: "clips/stub.wav"
    )

    async def _unavailable(*args: Any, **kwargs: Any) -> ModerationResult:
        return ModerationResult(flagged=False, available=False)

    monkeypatch.setattr("coval_bench.api.routers.arena.moderation_verdict", _unavailable)

    response = await client.post(
        "/v1/arena/battle", json={"prompt": "hello", "domain": "other"}, headers=_LABELER_HEADERS
    )
    assert response.status_code == 201


async def test_create_battle_429_when_cap_reached(
    client: AsyncClient, app: FastAPI, postgresql: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """At/over the daily cap -> 429, and synthesis is never attempted."""
    await _apply_arena_schema(_make_db_url(postgresql))
    await _insert_battle(postgresql)  # one battle already today

    app.state.settings = app.state.settings.model_copy(update={"arena_daily_battle_cap": 1})

    async def _no_synth(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("generate_battle must not run once the cap is reached")

    monkeypatch.setattr("coval_bench.api.routers.arena.generate_battle", _no_synth)

    response = await client.post(
        "/v1/arena/battle", json={"prompt": "hello", "domain": "other"}, headers=_LABELER_HEADERS
    )
    assert response.status_code == 429


async def test_create_battle_cap_disabled_when_zero(
    client: AsyncClient, app: FastAPI, postgresql: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A cap of 0 disables the limit: generation proceeds even with battles present."""
    await _apply_arena_schema(_make_db_url(postgresql))
    await _insert_battle(postgresql)
    await _insert_battle(postgresql)

    app.state.settings = app.state.settings.model_copy(update={"arena_daily_battle_cap": 0})
    monkeypatch.setattr("coval_bench.arena.generate.TTS_PROVIDERS", _fake_tts_providers(set()))
    monkeypatch.setattr(
        "coval_bench.arena.generate.store_clip", lambda settings, src: f"clips/{src.name}"
    )

    response = await client.post(
        "/v1/arena/battle", json={"prompt": "hello", "domain": "other"}, headers=_LABELER_HEADERS
    )
    assert response.status_code == 201


async def test_admin_reports_hidden_without_labeler_key(
    client: AsyncClient, postgresql: Any
) -> None:
    """Both admin reports 404 (not 403) without the labeler key."""
    await _apply_arena_schema(_make_db_url(postgresql))
    for path in ("/v1/arena/admin/cooccurrence", "/v1/arena/admin/convergence"):
        response = await client.get(path)
        assert response.status_code == 404


async def test_admin_cooccurrence_renders_battles(client: AsyncClient, postgresql: Any) -> None:
    """The heatmap includes the battled pair's identities."""
    await _apply_arena_schema(_make_db_url(postgresql))
    await _insert_battle(postgresql)
    await _insert_snapshot(postgresql)

    response = await client.get("/v1/arena/admin/cooccurrence", headers=_LABELER_HEADERS)
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert "elevenlabs/eleven_multilingual_v2" in response.text
    assert "cartesia/sonic-3" in response.text


async def test_admin_convergence_renders_history(client: AsyncClient, postgresql: Any) -> None:
    """The convergence chart includes models from snapshot history."""
    await _apply_arena_schema(_make_db_url(postgresql))
    await _insert_snapshot(postgresql)
    await _insert_snapshot(
        postgresql,
        computed_at=datetime(2026, 6, 19, 12, 0, tzinfo=UTC),
        votes_total=20,
        ci_half_width=35.0,
    )

    response = await client.get("/v1/arena/admin/convergence", headers=_LABELER_HEADERS)
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert "elevenlabs/eleven_multilingual_v2" in response.text


@pytest.mark.asyncio
async def test_battle_never_exposes_voice_ids(client: AsyncClient, postgresql: Any) -> None:
    """A voice id names its provider, so it would unblind the battle.

    ``aura-2-orion-en`` gives Deepgram away on sight. The blind endpoints must
    withhold the voice columns even though the row carries them.
    """
    await _apply_arena_schema(_make_db_url(postgresql))
    battle_id = await _insert_battle(
        postgresql,
        voice_a="aura-2-orion-en",
        voice_b="sonic-english-male",
        gender="male",
    )

    response = await client.get(f"/v1/arena/battle/{battle_id}", headers=_LABELER_HEADERS)

    assert response.status_code == 200
    body = response.text
    assert "aura-2-orion-en" not in body
    assert "sonic-english-male" not in body
    assert set(response.json()) == {"id", "prompt_text", "domain", "audio_a_url", "audio_b_url"}
    # Guard against a vacuous pass: the row really does carry the voice ids.
    assert await _stored_voice_a(postgresql, battle_id) == "aura-2-orion-en"


@pytest.mark.asyncio
async def test_reveal_never_exposes_voice_ids(client: AsyncClient, postgresql: Any) -> None:
    """Reveal discloses provider and model by design — voices stay out of it."""
    await _apply_arena_schema(_make_db_url(postgresql))
    battle_id = await _insert_battle(
        postgresql,
        voice_a="aura-2-orion-en",
        voice_b="sonic-english-male",
        gender="male",
    )
    await client.post(
        "/v1/arena/vote",
        json={"battle_id": battle_id, "outcome": "A_WIN", "voter_id": "ann-1"},
        headers=_LABELER_HEADERS,
    )

    response = await client.get(
        f"/v1/arena/battle/{battle_id}/reveal?voter_id=ann-1", headers=_LABELER_HEADERS
    )

    assert response.status_code == 200
    body = response.text
    assert "aura-2-orion-en" not in body
    assert "sonic-english-male" not in body
    assert "voice_a" not in body and "voice_b" not in body
    assert await _stored_voice_a(postgresql, battle_id) == "aura-2-orion-en"


@pytest.mark.asyncio
async def test_ungendered_battles_are_never_served(client: AsyncClient, postgresql: Any) -> None:
    """A vote on a pre-gender battle is discarded by the refit, so never offer one."""
    await _apply_arena_schema(_make_db_url(postgresql))
    await _insert_battle(postgresql, gender=None)

    assert (await client.get("/v1/arena/battle", headers=_LABELER_HEADERS)).status_code == 404

    gendered = await _insert_battle(postgresql, voice_a="a-f", voice_b="b-f", gender="female")
    response = await client.get("/v1/arena/battle", headers=_LABELER_HEADERS)

    assert response.status_code == 200
    assert response.json()["id"] == gendered
