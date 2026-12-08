# Copyright 2026 The Coval Benchmarks Authors
# SPDX-License-Identifier: Apache-2.0

"""``RegistryStore`` — typed read/write helpers for the model registry tables.

Mirrors ``db/arena_store.py``: async, uses the shared psycopg pool, all SQL is
parameterised (``%s``). Validation of what a row may say (tag vocabulary,
voice pool rules, provider existence) lives at the API boundary; this layer is
mechanical and enforces only atomicity, natural-key uniqueness, and the
edit-from-stale-row check. Every write lands a full before/after snapshot in
``model_history``.
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime
from typing import TYPE_CHECKING, Any, Literal, LiteralString

import psycopg
import psycopg.errors
import psycopg.rows
from psycopg.types.json import Jsonb
from psycopg_pool import AsyncConnectionPool
from pydantic import BaseModel, computed_field, field_validator

from coval_bench.registries.benchmarks import Benchmark
from coval_bench.registries.models import (
    Architecture,
    HexColor,
    Licensing,
    Orchestration,
    RegisteredModel,
    Source,
    Visibility,
    Voice,
)

if TYPE_CHECKING:
    from coval_bench.config import Settings

RegistryPool = AsyncConnectionPool[psycopg.AsyncConnection[psycopg.rows.DictRow]]
MetricShares = dict[str, frozenset[str]]


# Columns a PATCH may change. The modality is immutable: it selects the
# pipeline, so a modality flip is a new model, not an edit.
EDITABLE_FIELDS = frozenset(
    {
        "provider",
        "model",
        "voice",
        "voices",
        "creator",
        "source",
        "licensing",
        "on_prem",
        "region",
        "arena_enabled",
        "latency",
        "quality",
        "visibility",
        "tags",
        "color",
        "display_name",
        "architecture",
        "orchestration",
        "version",
        "price_usd",
    }
)


class DuplicateKey(Exception):
    """The write collided with an existing natural key or tag value."""


class StaleEdit(Exception):
    """The caller edited from a row that has since changed."""

    def __init__(self, current: ModelRecord) -> None:
        super().__init__(f"model {current.id} changed at {current.updated_at.isoformat()}")
        self.current = current


class TagRecord(BaseModel):
    """A row in ``benchmarks_v2.tags``."""

    value: str
    category: Literal["features"]
    label: str


class NewModel(BaseModel):
    """A model as POSTed, before the DB assigns identity and provenance."""

    modality: Benchmark
    provider: str
    model: str
    voice: str | None = None
    voices: tuple[Voice, ...] = ()
    creator: str | None = None
    source: Source = Source.OFFICIAL_API
    licensing: Licensing = Licensing.PROPRIETARY
    on_prem: bool = False
    region: Literal["us", "eu", "asia"] | None = None
    arena_enabled: bool = True
    latency: bool = True
    quality: bool = True
    visibility: Visibility = "partner"
    tags: tuple[str, ...] = ()
    color: HexColor = None
    display_name: str | None = None
    architecture: Architecture | None = None
    orchestration: Orchestration | None = None

    @field_validator("tags")
    @classmethod
    def _canonical_tags(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        """Tags are a set; reads alphabetize them, so writes must compare equal."""
        return tuple(sorted(set(value)))

    @computed_field
    @property
    def collected(self) -> bool:
        """Whether either switch is on."""
        return self.latency or self.quality


class ModelRecord(NewModel):
    """A row in ``benchmarks_v2.models`` with its tags."""

    id: int
    version: int = 1
    price_usd: float | None = None
    updated_by_user_id: str | None = None
    updated_by_org_id: str | None = None
    updated_by_email: str | None = None
    updated_at: datetime


class ModelChange(BaseModel):
    """A row in ``benchmarks_v2.model_history``."""

    id: int
    model_id: int
    modality: Benchmark
    provider: str
    model: str
    old: dict[str, Any] | None = None
    new: dict[str, Any]
    changed_by_user_id: str | None = None
    changed_by_org_id: str | None = None
    changed_by_email: str | None = None
    changed_at: datetime


_SELECT_MODELS = """
    SELECT m.id, m.modality, m.provider, m.model, m.voice, m.voices, m.creator,
           m.source, m.licensing, m.on_prem, m.region, m.arena_enabled,
           m.latency, m.quality, m.visibility, m.color, m.display_name,
           m.architecture, m.orchestration, m.version, m.price_usd, m.updated_by_user_id,
           m.updated_by_org_id, m.updated_by_email, m.updated_at,
           COALESCE(t.tags, '{}') AS tags
    FROM benchmarks_v2.models m
    LEFT JOIN (
        SELECT model_id, array_agg(tag ORDER BY tag) AS tags
        FROM benchmarks_v2.model_tags
        GROUP BY model_id
    ) t ON t.model_id = m.id
"""

_INSERT_MODEL = """
    INSERT INTO benchmarks_v2.models
        (modality, provider, model, voice, voices, creator, source, licensing,
         on_prem, region, arena_enabled, latency, quality, visibility, color, display_name,
         architecture, orchestration, updated_by_user_id, updated_by_org_id,
         updated_by_email)
    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s,
            %s)
    RETURNING id, updated_at
"""

_UPDATE_MODEL = """
    UPDATE benchmarks_v2.models
    SET provider = %s, model = %s, voice = %s, voices = %s, creator = %s,
        source = %s, licensing = %s, on_prem = %s, region = %s,
        arena_enabled = %s, latency = %s, quality = %s, visibility = %s, color = %s,
        display_name = %s, architecture = %s, orchestration = %s, version = %s,
        price_usd = %s,
        updated_by_user_id = %s, updated_by_org_id = %s, updated_by_email = %s,
        -- Strictly monotonic per row: the 412 stale check compares this exactly,
        -- so same-microsecond updates must still produce a new value.
        updated_at = GREATEST(now(), updated_at + interval '1 microsecond')
    WHERE id = %s
    RETURNING updated_at
"""

_INSERT_HISTORY = """
    INSERT INTO benchmarks_v2.model_history
        (model_id, modality, provider, model, old, new,
         changed_by_user_id, changed_by_org_id, changed_by_email)
    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
"""


# The same read for a database the latest column migrations have not reached
# yet, newest column first. The API deploys ahead of its migrations, and this is
# the read behind /v1/providers and the runner's roster — the whole site
# goes dark if it fails for the window between the two. Each missing column
# reads as unset until it exists.
_SELECT_MODELS_BEFORE_SWITCHES = _SELECT_MODELS.replace(
    "m.latency, m.quality,", "m.collected AS latency, m.collected AS quality,"
)
_SELECT_MODELS_BEFORE_PRICE = _SELECT_MODELS_BEFORE_SWITCHES.replace(
    "m.price_usd,", "NULL AS price_usd,"
)
_SELECT_MODELS_BEFORE_UPDATED_BY_ORG = _SELECT_MODELS_BEFORE_PRICE.replace(
    "m.updated_by_org_id,", "NULL AS updated_by_org_id,"
)
_SELECT_MODELS_BEFORE_VISIBILITY = _SELECT_MODELS_BEFORE_UPDATED_BY_ORG.replace(
    "m.visibility,", "CASE WHEN m.published THEN 'public' ELSE 'partner' END AS visibility,"
)
_SELECT_MODELS_BEFORE_VERSION = _SELECT_MODELS_BEFORE_VISIBILITY.replace(
    "m.version,", "1 AS version,"
)
_SELECT_MODELS_BEFORE_AGENT_KIND = _SELECT_MODELS_BEFORE_VERSION.replace(
    "m.architecture, m.orchestration,", "NULL AS architecture, NULL AS orchestration,"
)
_SELECT_MODELS_BEFORE_DISPLAY_NAME = _SELECT_MODELS_BEFORE_AGENT_KIND.replace(
    "m.display_name,", "NULL AS display_name,"
)
_SELECT_MODELS_BEFORE_COLOR = _SELECT_MODELS_BEFORE_DISPLAY_NAME.replace(
    "m.color,", "NULL AS color,"
)
_SELECT_MODELS_SHAPES: tuple[LiteralString, ...] = (
    _SELECT_MODELS,
    _SELECT_MODELS_BEFORE_SWITCHES,
    _SELECT_MODELS_BEFORE_PRICE,
    _SELECT_MODELS_BEFORE_UPDATED_BY_ORG,
    _SELECT_MODELS_BEFORE_VISIBILITY,
    _SELECT_MODELS_BEFORE_VERSION,
    _SELECT_MODELS_BEFORE_AGENT_KIND,
    _SELECT_MODELS_BEFORE_DISPLAY_NAME,
    _SELECT_MODELS_BEFORE_COLOR,
)


def _record(row: Mapping[str, Any]) -> ModelRecord:
    return ModelRecord.model_validate({**row, "tags": tuple(row["tags"])})


def _snapshot(record: ModelRecord) -> Jsonb:
    """The row minus the email label: scrubbing must not leave copies in history.

    The org is left out too; the history row names it in its own column.
    """
    return Jsonb(record.model_dump(mode="json", exclude={"updated_by_email", "updated_by_org_id"}))


class RegistryStore:
    """Per-pool persistence helper for the model and tag registries."""

    def __init__(self, pool: RegistryPool) -> None:
        self._pool = pool

    async def list_tags(self) -> list[TagRecord]:
        sql = "SELECT value, category, label FROM benchmarks_v2.tags ORDER BY value"
        async with self._pool.connection() as conn:
            rows = await (await conn.execute(sql)).fetchall()
        return [TagRecord.model_validate(dict(row)) for row in rows]

    async def insert_tag(self, tag: TagRecord) -> TagRecord:
        sql = """
            INSERT INTO benchmarks_v2.tags (value, category, label)
            VALUES (%s, %s, %s)
        """
        try:
            async with self._pool.connection() as conn, conn.transaction():
                await conn.execute(sql, (tag.value, tag.category, tag.label))
        except psycopg.errors.UniqueViolation as exc:
            raise DuplicateKey(f"tag {tag.value!r} already exists") from exc
        return tag

    async def list_models(self) -> list[ModelRecord]:
        async with self._pool.connection() as conn:
            rows = await self._select_models(conn, "ORDER BY m.id", ())
        return [_record(row) for row in rows]

    async def list_models_and_metric_levels(
        self,
    ) -> tuple[list[ModelRecord], dict[str, str] | None, MetricShares]:
        """The roster, each metric's visibility level and who it is shared with, on one connection.

        The levels are ``None`` when they cannot be read, so the roster still loads. A
        metric is shared with every partner while the ``shared_with`` column is missing.
        """
        async with self._pool.connection() as conn:
            rows = await self._select_models(conn, "ORDER BY m.id", ())
            try:
                level_rows = await self._select_metric_levels(conn)
            except psycopg.Error:
                await conn.rollback()
                return [_record(row) for row in rows], None, {}
        levels = {row["code"]: row["visibility"] for row in level_rows}
        shares = {
            row["code"]: frozenset(row["shared_with"])
            for row in level_rows
            if row.get("shared_with") is not None
        }
        return [_record(row) for row in rows], levels, shares

    @staticmethod
    async def _select_metric_levels(
        conn: psycopg.AsyncConnection[psycopg.rows.DictRow],
    ) -> list[psycopg.rows.DictRow]:
        try:
            return await (
                await conn.execute(
                    "SELECT code, visibility, shared_with FROM benchmarks_v2.metrics"
                )
            ).fetchall()
        except psycopg.errors.UndefinedColumn:
            await conn.rollback()
            return await (
                await conn.execute("SELECT code, visibility FROM benchmarks_v2.metrics")
            ).fetchall()

    async def get_model(self, model_id: int) -> ModelRecord | None:
        async with self._pool.connection() as conn:
            rows = await self._select_models(conn, "WHERE m.id = %s", (model_id,))
        return _record(rows[0]) if rows else None

    @staticmethod
    async def _select_models(
        conn: psycopg.AsyncConnection[psycopg.rows.DictRow],
        clause: LiteralString,
        params: tuple[Any, ...],
    ) -> list[psycopg.rows.DictRow]:
        """Read model rows, falling back to older shapes while a column is missing."""
        *newer, oldest = _SELECT_MODELS_SHAPES
        for sql in newer:
            try:
                return await (await conn.execute(f"{sql} {clause}", params)).fetchall()
            except psycopg.errors.UndefinedColumn:
                # The failed statement aborted the connection's implicit transaction;
                # clear it so the retry is not refused with InFailedSqlTransaction.
                await conn.rollback()
        return await (await conn.execute(f"{oldest} {clause}", params)).fetchall()

    async def insert_model(
        self,
        new: NewModel,
        *,
        user_id: str | None,
        org_id: str | None,
        email: str | None,
    ) -> ModelRecord:
        """Insert a model with its tags and a creation history row, atomically."""
        try:
            async with self._pool.connection() as conn, conn.transaction():
                row = await (
                    await conn.execute(
                        _INSERT_MODEL,
                        (
                            new.modality,
                            new.provider,
                            new.model,
                            new.voice,
                            Jsonb([voice.model_dump(mode="json") for voice in new.voices]),
                            new.creator,
                            new.source,
                            new.licensing,
                            new.on_prem,
                            new.region,
                            new.arena_enabled,
                            new.latency,
                            new.quality,
                            new.visibility,
                            new.color,
                            new.display_name,
                            new.architecture,
                            new.orchestration,
                            user_id,
                            org_id,
                            email,
                        ),
                    )
                ).fetchone()
                if row is None:  # pragma: no cover — unreachable after INSERT RETURNING
                    raise RuntimeError("INSERT INTO benchmarks_v2.models returned no row")
                record = ModelRecord.model_validate(
                    {
                        **new.model_dump(),
                        "id": row["id"],
                        "updated_by_user_id": user_id,
                        "updated_by_org_id": org_id,
                        "updated_by_email": email,
                        "updated_at": row["updated_at"],
                    }
                )
                await self._write_tags(conn, record.id, new.tags)
                await conn.execute(
                    _INSERT_HISTORY,
                    (
                        record.id,
                        record.modality,
                        record.provider,
                        record.model,
                        None,
                        _snapshot(record),
                        user_id,
                        org_id,
                        email,
                    ),
                )
        except psycopg.errors.UniqueViolation as exc:
            raise DuplicateKey(
                f"model ({new.modality}, {new.provider}, {new.model}) already exists"
            ) from exc
        return record

    async def update_model(
        self,
        model_id: int,
        changes: Mapping[str, Any],
        *,
        expected_updated_at: datetime,
        user_id: str | None,
        org_id: str | None,
        email: str | None,
    ) -> tuple[ModelRecord, ModelRecord] | None:
        """Apply *changes* to one model; return (before, after), or ``None`` if absent.

        Raises ``StaleEdit`` when the row changed since *expected_updated_at*, and
        ``DuplicateKey`` when a rename collides. A no-op returns before as after
        and writes nothing, so history only ever records real differences.
        """
        unknown = set(changes) - EDITABLE_FIELDS
        if unknown:
            raise ValueError(f"uneditable fields: {sorted(unknown)}")
        async with self._pool.connection() as conn, conn.transaction():
            row = await (
                await conn.execute(f"{_SELECT_MODELS} WHERE m.id = %s FOR UPDATE OF m", (model_id,))
            ).fetchone()
            if row is None:
                return None
            before = _record(row)
            if before.updated_at != expected_updated_at:
                raise StaleEdit(before)
            merged = ModelRecord.model_validate({**before.model_dump(), **dict(changes)})
            if merged == before:
                return before, before
            try:
                updated = await (
                    await conn.execute(
                        _UPDATE_MODEL,
                        (
                            merged.provider,
                            merged.model,
                            merged.voice,
                            Jsonb([voice.model_dump(mode="json") for voice in merged.voices]),
                            merged.creator,
                            merged.source,
                            merged.licensing,
                            merged.on_prem,
                            merged.region,
                            merged.arena_enabled,
                            merged.latency,
                            merged.quality,
                            merged.visibility,
                            merged.color,
                            merged.display_name,
                            merged.architecture,
                            merged.orchestration,
                            merged.version,
                            merged.price_usd,
                            user_id,
                            org_id,
                            email,
                            model_id,
                        ),
                    )
                ).fetchone()
            except psycopg.errors.UniqueViolation as exc:
                raise DuplicateKey(
                    f"a model named ({before.modality}, {merged.provider}, {merged.model}) exists"
                ) from exc
            if updated is None:  # pragma: no cover — unreachable, the row is locked
                raise RuntimeError("UPDATE benchmarks_v2.models returned no row")
            if merged.tags != before.tags:
                await conn.execute(
                    "DELETE FROM benchmarks_v2.model_tags WHERE model_id = %s", (model_id,)
                )
                await self._write_tags(conn, model_id, merged.tags)
            after = merged.model_copy(
                update={
                    "updated_by_user_id": user_id,
                    "updated_by_org_id": org_id,
                    "updated_by_email": email,
                    "updated_at": updated["updated_at"],
                }
            )
            await conn.execute(
                _INSERT_HISTORY,
                (
                    model_id,
                    after.modality,
                    after.provider,
                    after.model,
                    _snapshot(before),
                    _snapshot(after),
                    user_id,
                    org_id,
                    email,
                ),
            )
        return before, after

    async def history(self, model_id: int, limit: int = 5) -> list[ModelChange]:
        """The newest *limit* history rows for one model, newest first."""
        sql = """
            SELECT * FROM benchmarks_v2.model_history
            WHERE model_id = %s
            ORDER BY changed_at DESC, id DESC
            LIMIT %s
        """
        async with self._pool.connection() as conn:
            rows = await (await conn.execute(sql, (model_id, limit))).fetchall()
        return [ModelChange.model_validate(dict(row)) for row in rows]

    async def recent_history(self, per_model: int = 5) -> dict[int, list[ModelChange]]:
        """The newest *per_model* history rows for every model that has any."""
        sql = """
            SELECT * FROM (
                SELECT h.*,
                       row_number() OVER (
                           PARTITION BY model_id ORDER BY changed_at DESC, id DESC
                       ) AS rn
                FROM benchmarks_v2.model_history h
            ) numbered
            WHERE rn <= %s
            ORDER BY model_id, changed_at DESC, id DESC
        """
        async with self._pool.connection() as conn:
            rows = await (await conn.execute(sql, (per_model,))).fetchall()
        history: dict[int, list[ModelChange]] = {}
        for row in rows:
            change = ModelChange.model_validate(dict(row))
            history.setdefault(change.model_id, []).append(change)
        return history

    @staticmethod
    async def _write_tags(
        conn: psycopg.AsyncConnection[psycopg.rows.DictRow],
        model_id: int,
        tags: tuple[str, ...],
    ) -> None:
        if not tags:
            return
        async with conn.cursor() as cur:
            await cur.executemany(
                "INSERT INTO benchmarks_v2.model_tags (model_id, tag) VALUES (%s, %s)",
                [(model_id, tag) for tag in tags],
            )


def _registered(record: ModelRecord) -> RegisteredModel:
    """One row as the frozen object every consumer already expects."""
    return RegisteredModel(
        benchmark=record.modality,
        provider=record.provider,
        model=record.model,
        voice=record.voice,
        voices=record.voices,
        creator=record.creator,
        tags=record.tags,
        source=record.source,
        licensing=record.licensing,
        on_prem=record.on_prem,
        region=record.region,
        latency=record.latency,
        quality=record.quality,
        visibility=record.visibility,
        arena_enabled=record.arena_enabled,
        color=record.color,
        display_name=record.display_name,
        architecture=record.architecture,
        orchestration=record.orchestration,
        version=record.version,
    )


async def fetch_models(pool: RegistryPool) -> list[RegisteredModel]:
    """Every registered model, in catalogue order.

    Row id order is the order the models were created in, which is the order
    ``/v1/providers`` serves per modality.
    """
    return [_registered(record) for record in await RegistryStore(pool).list_models()]


async def fetch_models_and_metric_levels(
    pool: RegistryPool,
) -> tuple[list[tuple[int, RegisteredModel]], dict[str, str] | None, MetricShares]:
    """Every registered model with its row id, plus each metric's level and named shares."""
    records, levels, shares = await RegistryStore(pool).list_models_and_metric_levels()
    return [(record.id, _registered(record)) for record in records], levels, shares


async def fetch_models_with_ids(pool: RegistryPool) -> list[tuple[int, RegisteredModel]]:
    """Every registered model with its row id, in catalogue order."""
    return [(r.id, _registered(r)) for r in await RegistryStore(pool).list_models()]


def load_models(settings: Settings) -> list[RegisteredModel]:
    """Every registered model, read through a short-lived pool, for a command-line job."""
    import asyncio

    from coval_bench.db.conn import lifespan_pool

    async def _load() -> list[RegisteredModel]:
        async with lifespan_pool(settings) as pool:
            return await fetch_models(pool)

    return asyncio.run(_load())
