# Copyright 2026 The Coval Benchmarks Authors
# SPDX-License-Identifier: Apache-2.0

"""Shared fixtures for the Coval Benchmarks API test suite.

Uses ``pytest-postgresql`` with a session-scoped in-process Postgres.  The
schema is loaded into the template database once; each test gets a fresh
database cloned from it.  The FastAPI lifespan is managed by
``asgi_lifespan.LifespanManager`` so that the psycopg3 pool is properly opened
and closed for each test.

Tests use ``httpx.AsyncClient`` with ``ASGITransport`` — no real network calls.

Design note on the pool singleton:
``coval_bench.db.conn.get_pool`` is a module-level singleton.  After a test's
pool is closed, the singleton is in a closed state and cannot be reopened.  To
keep tests isolated we patch the ``lifespan_pool`` function to create a fresh
pool per test instead of reusing the singleton.
"""

from __future__ import annotations

import json
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from contextlib import asynccontextmanager
from datetime import datetime
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch
from uuid import uuid4

import jwt
import psycopg
import psycopg.rows
import pytest
import pytest_asyncio
from asgi_lifespan import LifespanManager
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
from psycopg.types.json import Jsonb
from psycopg_pool import AsyncConnectionPool
from pytest_postgresql import factories

from coval_bench.api.app import create_app
from coval_bench.arena.moderation import ModerationResult
from coval_bench.config import Settings
from coval_bench.db.dashboard_rollups import rebuild_slots
from coval_bench.db.dashboard_windows import refresh_window_views
from coval_bench.registries import RegisteredModel
from coval_bench.registries.metrics import METRIC_SPECS
from coval_bench.registries.provider_keys import PROVIDER_ENV
from tests.roster import TEST_ROSTER

ARENA_LABELER_KEY = "test-labeler-key"
MOCK_TOOLS_KEY = "test-mock-tools-key"  # noqa: S105 — a fixture value, not a credential
LLM_PROXY_KEY = "test-llm-proxy-key"  # noqa: S105 — a fixture value, not a credential

# The one early-access proof is a Clerk session token, so the app fixture wires a
# whole stub instance: an issuer, an authorized party, a signing key the stubbed
# JWKS lookup resolves, and org grants. Two synthetic embargoed models sit on one
# provider, with an org entitled to each — same provider on purpose: it proves the
# grants separate callers by model, not just by vendor.
CLERK_ISSUER = "https://clerk.test.example.com"
CLERK_PARTY = "https://benchmarks.test.example.com"
COVAL_ORG = "org_test_coval"

EA_PROVIDER = "acme"
EA_MODEL = "unreleased-stt"
EA_MODEL_OTHER = "unreleased-stt-2"
EA_ORG = "org_test_first"
EA_ORG_OTHER = "org_test_second"
CLERK_ORG_PROVIDERS = {
    EA_ORG: [f"{EA_PROVIDER}/{EA_MODEL}"],
    EA_ORG_OTHER: [f"{EA_PROVIDER}/{EA_MODEL_OTHER}"],
}

_CLERK_SIGNING_KEY = rsa.generate_private_key(public_exponent=65537, key_size=2048)
_CLERK_PUBLIC_PEM = _CLERK_SIGNING_KEY.public_key().public_bytes(
    encoding=serialization.Encoding.PEM,
    format=serialization.PublicFormat.SubjectPublicKeyInfo,
)


def mint_clerk_token(**claims: Any) -> str:
    """A session token the stubbed Clerk instance vouches for."""
    now = int(time.time())
    payload: dict[str, Any] = {"iss": CLERK_ISSUER, "iat": now, "exp": now + 60, "azp": CLERK_PARTY}
    payload.update(claims)
    return jwt.encode(payload, _CLERK_SIGNING_KEY, algorithm="RS256")


def bearer(**claims: Any) -> dict[str, str]:
    """Request headers proving whatever *claims* say (e.g. ``email=``, ``org_id=``)."""
    return {"Authorization": f"Bearer {mint_clerk_token(**claims)}"}


GOOGLE_ADMIN_EMAIL = "admin@test.example.com"
GOOGLE_AUDIENCE = "32555940559.apps.googleusercontent.com"

_GOOGLE_SIGNING_KEY = rsa.generate_private_key(public_exponent=65537, key_size=2048)
_GOOGLE_PUBLIC_PEM = _GOOGLE_SIGNING_KEY.public_key().public_bytes(
    encoding=serialization.Encoding.PEM,
    format=serialization.PublicFormat.SubjectPublicKeyInfo,
)


def mint_google_token(**claims: Any) -> str:
    now = int(time.time())
    payload: dict[str, Any] = {
        "iss": "https://accounts.google.com",
        "aud": GOOGLE_AUDIENCE,
        "sub": "google-sub-1",
        "email": GOOGLE_ADMIN_EMAIL,
        "email_verified": True,
        "iat": now,
        "exp": now + 3600,
    }
    payload.update(claims)
    return jwt.encode(payload, _GOOGLE_SIGNING_KEY, algorithm="RS256")


def stub_jwks(monkeypatch: pytest.MonkeyPatch) -> None:
    clerk_key = SimpleNamespace(key=_CLERK_PUBLIC_PEM)
    monkeypatch.setattr(
        "coval_bench.api.clerk._jwks",
        lambda issuer: SimpleNamespace(get_signing_key_from_jwt=lambda token: clerk_key),
    )
    google_key = SimpleNamespace(key=_GOOGLE_PUBLIC_PEM)
    monkeypatch.setattr(
        "coval_bench.api.google_auth._jwks",
        lambda: SimpleNamespace(get_signing_key_from_jwt=lambda token: google_key),
    )


def _make_db_url(postgresql: Any) -> str:
    """Build a postgresql:// URL from the pytest-postgresql fixture."""
    info = postgresql.info
    return f"postgresql://{info.user}:{info.password or ''}@{info.host}:{info.port}/{info.dbname}"


def _load_schema(**connect_kwargs: Any) -> None:
    """Create the benchmarks_v2 schema and tables needed by the API tests.

    Runs once against the template database; per-test databases are cloned
    from it.  Mirrors the Alembic migration (20260429_0001_init_schema)
    without requiring a full Alembic migration run.
    """
    with psycopg.connect(**connect_kwargs) as conn:
        conn.execute("CREATE SCHEMA IF NOT EXISTS benchmarks_v2")
        conn.execute("""
            CREATE TABLE IF NOT EXISTS benchmarks_v2.runs (
                id             bigserial PRIMARY KEY,
                started_at     timestamptz NOT NULL DEFAULT now(),
                finished_at    timestamptz,
                scheduled_at   timestamptz,
                runner_sha     text NOT NULL,
                dataset_id     text NOT NULL,
                dataset_sha256 text NOT NULL,
                status         text NOT NULL
                    CHECK (status IN ('running','succeeded','partial','failed')),
                error          text
            )
        """)
        # Mock tool-call log (mirrors migration 20260826_0022).
        conn.execute("""
            CREATE TABLE IF NOT EXISTS benchmarks_v2.mock_tool_calls (
                id             bigserial PRIMARY KEY,
                simulation_id  text,
                caller_number  text,
                tool           text NOT NULL CHECK (tool <> ''),
                args           jsonb NOT NULL CHECK (jsonb_typeof(args) = 'object'),
                matched_seed   text,
                response       jsonb NOT NULL,
                latency_ms     double precision NOT NULL
                               CHECK (latency_ms >= 0 AND latency_ms NOT IN (
                                   'NaN'::float8, 'Infinity'::float8, '-Infinity'::float8)),
                created_at     timestamptz NOT NULL DEFAULT now()
            )
        """)
        # Per-turn LLM proxy timing (mirrors migration 20260902_0026).
        conn.execute("""
            CREATE TABLE IF NOT EXISTS benchmarks_v2.llm_turns (
                id             bigserial PRIMARY KEY,
                simulation_id  text NOT NULL CHECK (simulation_id <> ''),
                turn_index     integer NOT NULL CHECK (turn_index >= 0),
                provider       text NOT NULL CHECK (provider <> ''),
                model          text NOT NULL CHECK (model <> ''),
                ttft_ms        double precision NOT NULL CHECK (
                    ttft_ms >= 0 AND ttft_ms NOT IN (
                        'NaN'::float8, 'Infinity'::float8, '-Infinity'::float8)),
                total_ms       double precision NOT NULL CHECK (total_ms >= ttft_ms),
                output_tokens  integer CHECK (output_tokens IS NULL OR output_tokens >= 0),
                created_at     timestamptz NOT NULL DEFAULT now()
            )
        """)
        # Storage tables (mirrors migration 20260818_0018).
        conn.execute("""
            CREATE TABLE IF NOT EXISTS benchmarks_v2.benchmark_observations (
                id uuid PRIMARY KEY, run_id bigint NOT NULL REFERENCES benchmarks_v2.runs(id),
                dataset_id text NOT NULL, dataset_sha256 text NOT NULL DEFAULT 'sha256test',
                sample_id text NOT NULL DEFAULT 'sample-1', provider text NOT NULL,
                model text NOT NULL, voice text, benchmark text NOT NULL,
                captured_at timestamptz NOT NULL DEFAULT now(),
                status text NOT NULL
            );
            CREATE TABLE IF NOT EXISTS benchmarks_v2.metric_evaluations (
                id uuid PRIMARY KEY,
                observation_id uuid NOT NULL REFERENCES benchmarks_v2.benchmark_observations(id),
                metric_type text NOT NULL, metric_version text NOT NULL,
                evaluation_variant text NOT NULL, status text NOT NULL,
                executor text NOT NULL DEFAULT 'fixture', external_request_id text,
                created_at timestamptz NOT NULL DEFAULT now()
            );
            CREATE TABLE IF NOT EXISTS benchmarks_v2.metric_values (
                metric_evaluation_id uuid NOT NULL REFERENCES benchmarks_v2.metric_evaluations(id),
                value_key text NOT NULL, unit text NOT NULL, value double precision NOT NULL,
                value_role text NOT NULL, PRIMARY KEY (metric_evaluation_id, value_key)
            );
            CREATE TABLE IF NOT EXISTS benchmarks_v2.metric_artifacts (
                id uuid PRIMARY KEY,
                metric_evaluation_id uuid NOT NULL REFERENCES benchmarks_v2.metric_evaluations(id)
            );
            CREATE TABLE IF NOT EXISTS benchmarks_v2.metric_values_by_bucket (
                provider text NOT NULL, model text NOT NULL, benchmark text NOT NULL,
                dataset_id text NOT NULL, metric_type text NOT NULL, metric_version text NOT NULL,
                evaluation_variant text NOT NULL, value_key text NOT NULL, unit text NOT NULL,
                bucket_at timestamptz NOT NULL, min_value double precision NOT NULL,
                p25 double precision NOT NULL, p50 double precision NOT NULL,
                p75 double precision NOT NULL,
                max_value double precision NOT NULL, value_sum double precision NOT NULL,
                sample_count integer NOT NULL
            )
        """)
        # Exercise the actual projection migration over the small API schema.
        # Full lifecycle constraints and migration rollback use the DB writer tests.
        projection = import_module(
            "coval_bench.db.migrations.versions.20260910_0031_dashboard_metric_values"
        )
        with patch.object(projection, "op", SimpleNamespace(execute=conn.execute)):
            projection.upgrade()
        for table in ("metric_values", "metric_artifacts"):
            conn.execute(
                f"CREATE TRIGGER {table}_guard_terminal BEFORE INSERT OR UPDATE OR DELETE "
                f"ON benchmarks_v2.{table} FOR EACH ROW "
                "EXECUTE FUNCTION benchmarks_v2.guard_terminal_metric_payload()"
            )  # noqa: S608 — table names are fixed fixture constants.
        saved = import_module(
            "coval_bench.db.migrations.versions.20260914_0034_dashboard_aggregates"
        )
        with patch.object(saved, "op", SimpleNamespace(execute=conn.execute)):
            saved.upgrade()
        metric_ids = import_module(
            "coval_bench.db.migrations.versions.20260914_0035_dashboard_metric_ids"
        )
        with patch.object(metric_ids, "op", SimpleNamespace(execute=conn.execute)):
            metric_ids.upgrade()
        lifecycle = import_module(
            "coval_bench.db.migrations.versions.20260818_0018_normalized_benchmark_storage"
        )
        statements: list[str] = []
        with patch.object(lifecycle, "op", SimpleNamespace(execute=statements.append)):
            lifecycle.upgrade()
        # Use the shipped validator; full payload constraints use the writer fixture.
        lifecycle_sql = statements[0]
        start = lifecycle_sql.index("CREATE FUNCTION benchmarks_v2.validate_metric_transition()")
        end = lifecycle_sql.index(
            "CREATE FUNCTION benchmarks_v2.guard_immutable_preprocessing_artifact()", start
        )
        conn.execute(lifecycle_sql[start:end])
        metric_ids_migration = import_module(
            "coval_bench.db.migrations.versions.20260915_0036_normalized_metric_ids"
        )
        with patch.object(metric_ids_migration, "op", SimpleNamespace(execute=conn.execute)):
            metric_ids_migration.upgrade()
        for table in ("metric_evaluations", "dashboard_metric_values", "metric_values_by_bucket"):
            conn.execute(f"ALTER TABLE benchmarks_v2.{table} ALTER COLUMN metric_id SET NOT NULL")  # noqa: S608 — fixed fixture table names.
            conn.execute(
                f"ALTER TABLE benchmarks_v2.{table} VALIDATE CONSTRAINT {table}_metric_id_fkey"
            )  # noqa: S608 — fixed fixture table names.
        closed_buckets = import_module(
            "coval_bench.db.migrations.versions.20261008_0044_closed_bucket_rollups"
        )
        with patch.object(closed_buckets, "op", SimpleNamespace(execute=conn.execute)):
            closed_buckets.upgrade()
        legacy_drop = import_module(
            "coval_bench.db.migrations.versions.20261010_0045_drop_legacy_results"
        )
        with patch.object(legacy_drop, "op", SimpleNamespace(execute=conn.execute)):
            legacy_drop.upgrade()
        pooled_only = import_module(
            "coval_bench.db.migrations.versions.20261102_0047_pooled_wer_only"
        )
        with patch.object(pooled_only, "op", SimpleNamespace(execute=conn.execute)):
            pooled_only.upgrade()
        pooled_workflow = import_module(
            "coval_bench.db.migrations.versions.20261107_0049_pool_s2s_conditions"
        )
        with patch.object(pooled_workflow, "op", SimpleNamespace(execute=conn.execute)):
            pooled_workflow.upgrade()
        # Prod had every registry metric before visibility arrived, so they stayed public.
        for metric, spec in METRIC_SPECS.items():
            conn.execute(
                "INSERT INTO benchmarks_v2.metrics (code, display_name) VALUES (%s, %s)"
                " ON CONFLICT (code) DO NOTHING",
                (metric.value, spec.display_name),
            )
        visibility = import_module(
            "coval_bench.db.migrations.versions.20261116_0064_metric_visibility"
        )
        with patch.object(visibility, "op", SimpleNamespace(execute=conn.execute)):
            visibility.upgrade()
        # Model/tag registry tables (mirrors migration 20260824_0020).
        conn.execute("""
            CREATE TABLE IF NOT EXISTS benchmarks_v2.models (
                id            bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
                modality      text NOT NULL CHECK (modality IN ('STT','TTS','S2S','LLM')),
                provider      text NOT NULL CHECK (provider <> ''),
                model         text NOT NULL CHECK (model <> ''),
                voice         text CHECK (voice IS NULL OR voice <> ''),
                voices        jsonb NOT NULL DEFAULT '[]' CHECK (jsonb_typeof(voices) = 'array'),
                creator       text CHECK (creator IS NULL OR creator <> ''),
                source        text NOT NULL DEFAULT 'official-api' CHECK (source <> ''),
                licensing     text NOT NULL DEFAULT 'proprietary' CHECK (licensing <> ''),
                on_prem       boolean NOT NULL DEFAULT false,
                region        text CHECK (region IN ('us','eu','asia')),
                arena_enabled boolean NOT NULL DEFAULT true,
                collected     boolean NOT NULL,
                published     boolean NOT NULL,
                color         text CHECK (color IS NULL OR color ~ '^#[0-9a-f]{6}$'),
                display_name  text CHECK (display_name IS NULL OR display_name <> ''),
                architecture  text CHECK (architecture IN ('speech-to-speech', 'cascaded')),
                orchestration text CHECK (orchestration IN ('harness', 'platform')),
                version       integer NOT NULL DEFAULT 1 CHECK (version >= 1),
                updated_by_user_id text NOT NULL CHECK (updated_by_user_id <> ''),
                updated_by_email   text CHECK (updated_by_email IS NULL OR updated_by_email <> ''),
                updated_at    timestamptz NOT NULL DEFAULT now(),
                UNIQUE (modality, provider, model),
                CHECK (modality = 'S2S' OR (architecture IS NULL AND orchestration IS NULL))
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS benchmarks_v2.tags (
                value    text PRIMARY KEY CHECK (value <> ''),
                category text NOT NULL CHECK (category = 'features'),
                label    text NOT NULL CHECK (label <> '')
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS benchmarks_v2.model_tags (
                model_id bigint NOT NULL REFERENCES benchmarks_v2.models(id) ON DELETE CASCADE,
                tag      text NOT NULL REFERENCES benchmarks_v2.tags(value),
                PRIMARY KEY (model_id, tag)
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS benchmarks_v2.probe_results (
                id             bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
                model_id       bigint NOT NULL REFERENCES benchmarks_v2.models (id),
                voice          text,
                scheduled_at   timestamptz NOT NULL,
                sent_at        timestamptz NOT NULL,
                ttft_ms        double precision,
                ttfs_ms        double precision,
                ttfa_ms        double precision,
                ttfa_leading_silence_ms double precision,
                ttfa_roundtrip_ms double precision
                    GENERATED ALWAYS AS (ttfa_ms - ttfa_leading_silence_ms) STORED,
                status         text NOT NULL,
                error          text,
                failure_origin text,
                status_code    integer,
                UNIQUE (model_id, scheduled_at)
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS benchmarks_v2.sweeps (
                id              bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
                model_id        bigint NOT NULL REFERENCES benchmarks_v2.models (id),
                model_version   integer NOT NULL,
                dataset_id      text NOT NULL,
                dataset_version text NOT NULL,
                created_at      timestamptz NOT NULL DEFAULT now(),
                completed_at    timestamptz,
                UNIQUE (model_id, model_version, dataset_id, dataset_version)
            );
            CREATE TABLE IF NOT EXISTS benchmarks_v2.sweep_results (
                id        bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
                sweep_id  bigint NOT NULL REFERENCES benchmarks_v2.sweeps (id),
                sample_id text NOT NULL,
                voice     text NOT NULL DEFAULT '',
                transcript text,
                timings    jsonb NOT NULL DEFAULT '{}'::jsonb,
                audio_uri  text,
                created_at timestamptz NOT NULL DEFAULT now(),
                UNIQUE (sweep_id, sample_id, voice)
            );
            CREATE TABLE IF NOT EXISTS benchmarks_v2.sweep_scores (
                id              bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
                sweep_result_id bigint NOT NULL REFERENCES benchmarks_v2.sweep_results (id),
                metric          text NOT NULL,
                metric_version  text NOT NULL,
                errors          integer NOT NULL,
                reference_units integer NOT NULL,
                UNIQUE (sweep_result_id, metric, metric_version)
            );
            CREATE TABLE IF NOT EXISTS benchmarks_v2.sweep_queue (
                sweep_id   bigint NOT NULL REFERENCES benchmarks_v2.sweeps (id),
                sample_id  text NOT NULL,
                voice      text NOT NULL DEFAULT '',
                tries_left integer NOT NULL DEFAULT 3,
                last_error text,
                PRIMARY KEY (sweep_id, sample_id, voice)
            );
            CREATE TABLE IF NOT EXISTS benchmarks_v2.s2s_queue (
                sweep_id      bigint NOT NULL REFERENCES benchmarks_v2.sweeps (id),
                test_case     text NOT NULL,
                persona       text NOT NULL,
                repeat        integer NOT NULL,
                tries_left    integer NOT NULL DEFAULT 3,
                last_error    text,
                claimed_at    timestamptz,
                simulation_id text UNIQUE,
                PRIMARY KEY (sweep_id, test_case, persona, repeat)
            );
            CREATE TABLE IF NOT EXISTS benchmarks_v2.s2s_results (
                id            bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
                sweep_id      bigint NOT NULL REFERENCES benchmarks_v2.sweeps (id),
                test_case     text NOT NULL,
                persona       text NOT NULL,
                repeat        integer NOT NULL,
                simulation_id text NOT NULL UNIQUE,
                created_at    timestamptz NOT NULL DEFAULT now(),
                UNIQUE (sweep_id, test_case, persona, repeat)
            );
            CREATE TABLE IF NOT EXISTS benchmarks_v2.s2s_scores (
                id              bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
                s2s_result_id   bigint NOT NULL REFERENCES benchmarks_v2.s2s_results (id),
                metric          text NOT NULL,
                metric_version  text NOT NULL,
                value           double precision NOT NULL,
                reference_units integer NOT NULL,
                UNIQUE (s2s_result_id, metric, metric_version)
            );
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS benchmarks_v2.model_history (
                id        bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
                model_id  bigint NOT NULL,
                modality  text NOT NULL CHECK (modality IN ('STT','TTS','S2S','LLM')),
                provider  text NOT NULL CHECK (provider <> ''),
                model     text NOT NULL CHECK (model <> ''),
                old       jsonb CHECK (old IS NULL OR jsonb_typeof(old) = 'object'),
                new       jsonb NOT NULL CHECK (jsonb_typeof(new) = 'object'),
                changed_by_user_id text NOT NULL CHECK (changed_by_user_id <> ''),
                changed_by_org_id  text
                    CHECK (changed_by_org_id IS NULL OR changed_by_org_id <> ''),
                changed_by_email   text CHECK (changed_by_email IS NULL OR changed_by_email <> ''),
                changed_at timestamptz NOT NULL DEFAULT now()
            )
        """)
        conn.execute("""
            CREATE INDEX IF NOT EXISTS model_history_model_id_changed_at
                ON benchmarks_v2.model_history (model_id, changed_at DESC)
        """)
        benchmark_registry = import_module(
            "coval_bench.db.migrations.versions.20261117_0065_benchmark_registry"
        )
        with patch.object(benchmark_registry, "op", SimpleNamespace(execute=conn.execute)):
            benchmark_registry.upgrade()
        companies = import_module("coval_bench.db.migrations.versions.20261117_0066_companies")
        with patch.object(companies, "op", SimpleNamespace(execute=conn.execute)):
            companies.upgrade()
        model_visibility = import_module(
            "coval_bench.db.migrations.versions.20261117_0067_model_visibility"
        )
        with patch.object(model_visibility, "op", SimpleNamespace(execute=conn.execute)):
            model_visibility.upgrade()
        benchmark_visibility = import_module(
            "coval_bench.db.migrations.versions.20261117_0068_benchmark_visibility"
        )
        with patch.object(benchmark_visibility, "op", SimpleNamespace(execute=conn.execute)):
            benchmark_visibility.upgrade()
        updated_by_org = import_module(
            "coval_bench.db.migrations.versions.20261119_0069_updated_by_org"
        )
        with patch.object(updated_by_org, "op", SimpleNamespace(execute=conn.execute)):
            updated_by_org.upgrade()
        model_price = import_module("coval_bench.db.migrations.versions.20261124_0072_model_price")
        with patch.object(model_price, "op", SimpleNamespace(execute=conn.execute)):
            model_price.upgrade()
        metric_collected = import_module(
            "coval_bench.db.migrations.versions.20261120_0070_metric_collected"
        )
        with patch.object(metric_collected, "op", SimpleNamespace(execute=conn.execute)):
            metric_collected.upgrade()
        metric_shared_with = import_module(
            "coval_bench.db.migrations.versions.20261130_0074_metric_shared_with"
        )
        with patch.object(metric_shared_with, "op", SimpleNamespace(execute=conn.execute)):
            metric_shared_with.upgrade()
        # Pricing log (mirrors migration 20260903_0027).
        conn.execute("""
            CREATE TABLE IF NOT EXISTS benchmarks_v2.pricing_rates (
                id                  bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
                benchmark           text NOT NULL CHECK (benchmark IN ('STT','TTS','S2S')),
                provider            text NOT NULL CHECK (provider <> ''),
                model               text NOT NULL CHECK (model <> ''),
                unit                text CHECK (unit IS NULL OR unit <> ''),
                price_usd           numeric CHECK (price_usd IS NULL OR price_usd > 0),
                effective_from      date NOT NULL,
                source_url          text CHECK (source_url IS NULL OR source_url <> ''),
                notes               text CHECK (notes IS NULL OR notes <> ''),
                recorded_by_user_id text NOT NULL CHECK (recorded_by_user_id <> ''),
                recorded_by_email   text
                    CHECK (recorded_by_email IS NULL OR recorded_by_email <> ''),
                recorded_at         timestamptz NOT NULL DEFAULT now(),
                CHECK ((unit IS NULL) = (price_usd IS NULL)),
                CHECK (price_usd IS NULL OR source_url IS NOT NULL)
            )
        """)


TAG_VOCABULARY: tuple[tuple[str, str], ...] = (
    ("multilingual", "Multilingual"),
    ("vad", "VAD"),
    ("diarization", "Diarization"),
    ("translation", "Translation"),
    ("code-switching", "Code switching"),
    ("keyterm-biasing", "Keyterm biasing"),
    ("voice-cloning", "Voice cloning"),
    ("emotion-control", "Emotion control"),
)


def _seed_registry(**connect_kwargs: Any) -> None:
    """Fill the registry tables from the code registry, as the seed migration does.

    The API reads its roster from these tables, so every catalogue-facing test
    needs them populated. Loaded into the template database once.
    """
    with psycopg.connect(**connect_kwargs) as conn:
        for value, label in TAG_VOCABULARY:
            conn.execute(
                "INSERT INTO benchmarks_v2.tags (value, category, label) VALUES (%s, %s, %s)"
                " ON CONFLICT DO NOTHING",
                (value, "features", label),
            )
        _insert_models(conn, TEST_ROSTER)
        _insert_rates(conn, SEED_RATES)
        conn.commit()


def _insert_models(conn: psycopg.Connection[Any], models: Sequence[RegisteredModel]) -> None:
    """Insert registry objects as rows."""
    for model in models:
        row = conn.execute(
            """
            INSERT INTO benchmarks_v2.models
                (modality, provider, model, voice, voices, creator, source, licensing,
                 on_prem, region, arena_enabled, collected, visibility, color,
                 display_name, architecture, orchestration, updated_by_user_id)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, 'tests')
            RETURNING id
            """,
            (
                str(model.benchmark),
                model.provider,
                model.model,
                model.voice,
                Jsonb([v.model_dump(mode="json") for v in model.voices]),
                model.creator,
                str(model.source),
                str(model.licensing),
                model.on_prem,
                model.region,
                model.arena_enabled,
                model.collected,
                model.visibility,
                model.color,
                model.display_name,
                model.architecture,
                model.orchestration,
            ),
        ).fetchone()
        assert row is not None
        for tag in model.tags:
            conn.execute(
                "INSERT INTO benchmarks_v2.model_tags (model_id, tag) VALUES (%s, %s)",
                (row[0], str(tag)),
            )


# One published rate per priced benchmark, on the test roster, keyed like the
# migration's seed rows: (benchmark, provider, model, unit, price, from, source, notes).
SEED_RATES: tuple[tuple[str, ...], ...] = (
    (
        "STT",
        "seed",
        "stt",
        "per_minute",
        "0.0048",
        "2026-08-24",
        "https://seed.example/pricing",
        "Pay as you go.",
    ),
    (
        "TTS",
        "seed",
        "tts-a",
        "per_1k_chars",
        "0.030",
        "2026-08-10",
        "https://seed.example/pricing",
        "Pay as you go.",
    ),
)


def _insert_rates(conn: psycopg.Connection[Any], rows: Sequence[Sequence[str]]) -> None:
    """Record rates into the pricing log, as the seed migration does."""
    for row in rows:
        conn.execute(
            "INSERT INTO benchmarks_v2.pricing_rates (benchmark, provider, model, unit, price_usd,"
            " effective_from, source_url, notes, recorded_by_user_id)"
            " VALUES (%s, %s, %s, %s, %s::numeric, %s::date, %s, %s, 'tests')",
            tuple(row),
        )


def add_models(postgresql: Any, *models: RegisteredModel) -> None:
    """Add models to one test's database, on top of the seeded registry."""
    with psycopg.connect(_make_db_url(postgresql)) as conn:
        _insert_models(conn, models)
        conn.commit()


def set_company_org(postgresql: Any, company: str, org_id: str) -> None:
    """Give *company* the Clerk org *org_id* in one test's database."""
    with psycopg.connect(_make_db_url(postgresql)) as conn:
        conn.execute(
            "INSERT INTO benchmarks_v2.companies (slug, name, clerk_org_id, updated_by_user_id)"
            " VALUES (%s, %s, %s, 'tests')",
            (company, company, org_id),
        )
        conn.commit()


postgresql_proc = factories.postgresql_proc(load=[_load_schema, _seed_registry])
postgresql = factories.postgresql("postgresql_proc")


@pytest_asyncio.fixture
async def app(
    postgresql: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> AsyncIterator[FastAPI]:
    """FastAPI app fixture with a real in-process Postgres.

    Creates a fresh pool per test (bypassing the module-level singleton) to
    ensure tests are fully isolated.
    """
    dsn = _make_db_url(postgresql)

    # The default arena_audio_dir is CWD-relative: clips would land in the repo.
    monkeypatch.setenv("ARENA_AUDIO_DIR", str(tmp_path / "arena-audio"))

    monkeypatch.setenv("DATABASE_URL", dsn)
    monkeypatch.setenv("DATASET_BUCKET", "test-bucket")
    monkeypatch.setenv("DATASET_ID", "librispeech-test-clean-50")
    monkeypatch.setenv("POSTHOG_DISABLED", "true")
    monkeypatch.setenv("RESULTS_CURSOR_KEY", "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA=")
    monkeypatch.setenv("ARENA_LABELER_KEY", ARENA_LABELER_KEY)
    monkeypatch.setenv("MOCK_TOOLS_SECRET", MOCK_TOOLS_KEY)
    monkeypatch.setenv("LLM_PROXY_SECRET", LLM_PROXY_KEY)
    monkeypatch.setenv("PHONELY_API_KEY", "test-phonely-key")
    monkeypatch.setenv("PHONELY_AGENT_ID", "test-phonely-agent")
    monkeypatch.setenv("PHONELY_BASE_URL", "http://phonely.invalid")
    monkeypatch.setenv("CLERK_ISSUER", CLERK_ISSUER)
    monkeypatch.setenv("CLERK_AUTHORIZED_PARTIES", json.dumps([CLERK_PARTY]))
    monkeypatch.setenv("CLERK_ORG_PROVIDERS", json.dumps(CLERK_ORG_PROVIDERS))
    monkeypatch.setenv("CLERK_COVAL_ORG", COVAL_ORG)
    monkeypatch.setenv("CLERK_SECRET_KEY", "sk_test_not_real")
    stub_jwks(monkeypatch)
    # Battle generation screens prompts through the moderation API. Without this the
    # suite would reach the network on any machine that has the key exported.
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    # The mock appliance posts a span to Coval for every correlated tool call when a
    # key is present. A developer's exported key must not turn the suite into traffic.
    monkeypatch.delenv("COVAL_API_KEY", raising=False)

    # Arena pairing drops providers whose key is not configured, so a service with no
    # keys has no roster and every battle is a 503. Prod mounts every provider key, so
    # the fixture does too. OPENAI_API_KEY stays unset on purpose above, which simply
    # leaves openai out of the roster.
    for env_var in set(PROVIDER_ENV.values()) - {"OPENAI_API_KEY"}:
        monkeypatch.setenv(env_var, "test-provider-key")

    settings = Settings()

    # Patch lifespan_pool in app.py to always create a fresh pool, bypassing
    # the module-level singleton which cannot be reopened once closed.
    PoolType = AsyncConnectionPool[psycopg.AsyncConnection[psycopg.rows.DictRow]]

    @asynccontextmanager
    async def fresh_lifespan_pool(s: Settings) -> AsyncIterator[PoolType]:
        pool: PoolType = AsyncConnectionPool(
            conninfo=str(s.database_url),
            min_size=1,
            max_size=2,
            open=False,
            kwargs={"autocommit": False, "row_factory": psycopg.rows.dict_row},
        )
        await pool.open()
        try:
            yield pool
        finally:
            await pool.close()

    monkeypatch.setattr("coval_bench.api.app.lifespan_pool", fresh_lifespan_pool)

    test_app = create_app(settings)
    # The module-level limiter otherwise shares one quota across unrelated tests.
    test_app.state.limiter.reset()
    async with LifespanManager(test_app):
        yield test_app


@pytest.fixture(autouse=True)
def moderation_allows(monkeypatch: pytest.MonkeyPatch) -> None:
    """Default every test to a reachable moderator that flags nothing.

    Battle generation fails closed when moderation is unavailable, and the suite has no
    API key, so without this every create-battle test would 503 regardless of subject.
    Tests about screening override it.
    """

    async def _clean(*args: Any, **kwargs: Any) -> ModerationResult:
        return ModerationResult(flagged=False, available=True)

    monkeypatch.setattr("coval_bench.api.routers.arena.moderation_verdict", _clean)


@pytest.fixture
def app_factory(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> Callable[[dict[str, str] | None], Awaitable[FastAPI]]:
    """Build an app with a stubbed pool so lifespan and analytics wiring can be
    tested without spinning up Postgres. The caller drives the lifespan.
    """

    async def _factory(extra_env: dict[str, str] | None = None) -> FastAPI:
        monkeypatch.setenv("DATABASE_URL", "postgresql://runner:password@localhost:5432/benchmarks")
        monkeypatch.setenv("DATASET_BUCKET", "test-bucket")
        monkeypatch.setenv("DATASET_ID", "stt-v1")
        monkeypatch.setenv("POSTHOG_DISABLED", "true")
        monkeypatch.setenv("ARENA_AUDIO_DIR", str(tmp_path / "arena-audio"))
        for key, value in (extra_env or {}).items():
            monkeypatch.setenv(key, value)

        @asynccontextmanager
        async def stub_lifespan_pool(s: Settings) -> AsyncIterator[MagicMock]:
            yield MagicMock()

        monkeypatch.setattr("coval_bench.api.app.lifespan_pool", stub_lifespan_pool)
        return create_app(Settings())

    return _factory


@pytest_asyncio.fixture
async def client(app: FastAPI) -> AsyncIterator[AsyncClient]:
    """httpx AsyncClient pointed at the test FastAPI app."""
    async with AsyncClient(
        transport=ASGITransport(app=app),
        base_url="http://test",
    ) as c:
        yield c


async def _insert_run(postgresql: Any, **kwargs: Any) -> int:
    """Helper: insert a run row and return its id."""
    dsn = _make_db_url(postgresql)
    aconn = await psycopg.AsyncConnection.connect(dsn, autocommit=True)
    try:
        defaults: dict[str, Any] = {
            "runner_sha": "abc123",
            "dataset_id": "librispeech-test-clean-50",
            "dataset_sha256": "sha256test",
            "status": "succeeded",
            "scheduled_at": None,
        }
        defaults.update(kwargs)
        row = await aconn.execute(
            """
            INSERT INTO benchmarks_v2.runs
                (runner_sha, dataset_id, dataset_sha256, status, scheduled_at)
            VALUES
                (%(runner_sha)s, %(dataset_id)s, %(dataset_sha256)s, %(status)s,
                 %(scheduled_at)s)
            RETURNING id
            """,
            defaults,
        )
        result = await row.fetchone()
        assert result is not None
        return int(result[0])
    finally:
        await aconn.close()


async def _publish(postgresql: Any) -> None:
    """Build the rollups and publish the window views the dashboard reads."""
    async with await psycopg.AsyncConnection.connect(
        _make_db_url(postgresql), row_factory=psycopg.rows.dict_row
    ) as conn:
        rows = await (
            await conn.execute(
                "SELECT DISTINCT scheduled_at FROM benchmarks_v2.runs"
                " WHERE scheduled_at IS NOT NULL"
            )
        ).fetchall()
        async with conn.transaction():
            await rebuild_slots(conn, [row["scheduled_at"] for row in rows])
    pool: AsyncConnectionPool[psycopg.AsyncConnection[psycopg.rows.DictRow]] = AsyncConnectionPool(
        conninfo=_make_db_url(postgresql),
        min_size=1,
        max_size=1,
        open=False,
        kwargs={"autocommit": True, "row_factory": psycopg.rows.dict_row},
    )
    await pool.open()
    try:
        await refresh_window_views(pool)
    finally:
        await pool.close()


_WER_COUNT_KEYS = ("substitution_count", "deletion_count", "insertion_count", "reference_words")


async def _insert_metric(
    postgresql: Any,
    run_id: int,
    *,
    dataset_id: str,
    metric_type: str,
    values: dict[str, float],
    primary_key: str = "primary",
    benchmark: str = "STT",
    observation_status: str = "succeeded",
    evaluation_status: str = "succeeded",
    metric_version: str = "v1",
    evaluation_variant: str = "default",
    provider: str = "deepgram",
    model: str = "nova-3",
    captured_at: datetime | None = None,
    counted: bool = True,
) -> None:
    """Seed one evaluation.

    A WER row without explicit counts gets its value as errors over 100 reference
    words, so equal-weight clips pool to the same figure a per-clip mean gives.
    """
    if counted and metric_type == "WER" and "reference_words" not in values:
        values = {
            **values,
            "substitution_count": values[primary_key],
            "deletion_count": 0.0,
            "insertion_count": 0.0,
            "reference_words": 100.0,
        }
    observation_id, evaluation_id = uuid4(), uuid4()
    async with await psycopg.AsyncConnection.connect(
        _make_db_url(postgresql), autocommit=True
    ) as conn:
        await conn.execute(
            """INSERT INTO benchmarks_v2.benchmark_observations
               (id, run_id, dataset_id, provider, model, benchmark, captured_at, status)
               VALUES (%s, %s, %s, %s, %s, %s, COALESCE(%s, now()), %s)""",
            (
                observation_id,
                run_id,
                dataset_id,
                provider,
                model,
                benchmark,
                captured_at,
                observation_status,
            ),
        )
        await conn.execute(
            """INSERT INTO benchmarks_v2.metric_evaluations
               (id, observation_id, metric_type, metric_version, evaluation_variant, status)
               VALUES (%s, %s, %s, %s, %s, 'queued')""",
            (evaluation_id, observation_id, metric_type, metric_version, evaluation_variant),
        )
        await conn.execute(
            "UPDATE benchmarks_v2.metric_evaluations SET status = 'running' WHERE id = %s",
            (evaluation_id,),
        )
        for key, component in values.items():
            await conn.execute(
                """INSERT INTO benchmarks_v2.metric_values
                   (metric_evaluation_id, value_key, unit, value, value_role)
                   VALUES (%s, %s, %s, %s, %s)""",
                (
                    evaluation_id,
                    key,
                    "count" if key in _WER_COUNT_KEYS else "percent",
                    component,
                    "primary" if key == primary_key else "component",
                ),
            )
        await conn.execute(
            "UPDATE benchmarks_v2.metric_evaluations SET status = %s WHERE id = %s",
            (evaluation_status, evaluation_id),
        )


async def _insert_value(
    postgresql: Any,
    run_id: int,
    value: float,
    *,
    dataset_id: str = "stt-v1",
    metric_type: str = "WER",
    **kwargs: Any,
) -> None:
    """Seed one evaluation carrying only a primary value."""
    await _insert_metric(
        postgresql,
        run_id,
        dataset_id=dataset_id,
        metric_type=metric_type,
        values={"primary": value},
        **kwargs,
    )
