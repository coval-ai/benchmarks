# Copyright 2026 The Coval Benchmarks Authors
# SPDX-License-Identifier: Apache-2.0

"""``ArenaStore`` — typed read/write helpers for the ``arena`` schema.

Mirrors ``db/writer.py``: async, uses the shared psycopg pool, all SQL is
parameterised (``%s``) — no string interpolation with caller data. Raw votes
are the source of truth; ratings are refit from them elsewhere.
"""

from __future__ import annotations

from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from datetime import datetime
from typing import LiteralString
from uuid import UUID

import psycopg
import psycopg.rows
from psycopg_pool import AsyncConnectionPool

from coval_bench.db.models import (
    Battle,
    Gender,
    LeaderboardSnapshot,
    PairingRating,
    Vote,
    VoteOutcome,
    VoterType,
)

ArenaPool = AsyncConnectionPool[psycopg.AsyncConnection[psycopg.rows.DictRow]]

_SNAPSHOT_LOCK_ACQUIRE = "SELECT pg_try_advisory_lock(hashtextextended('arena_snapshot', 0))"
_SNAPSHOT_LOCK_RELEASE = "SELECT pg_advisory_unlock(hashtextextended('arena_snapshot', 0))"


class ArenaStore:
    """Per-pool persistence helper for arena battles and votes."""

    def __init__(
        self,
        pool: ArenaPool,
    ) -> None:
        self._pool = pool

    async def insert_battle(self, battle: Battle) -> Battle:
        """Insert one ``arena.battles`` row; return it with ``id``/``created_at``."""
        sql = """
            INSERT INTO arena.battles
                (provider_a, model_a, provider_b, model_b, domain,
                 prompt_text, audio_a_url, audio_b_url, voice_a, voice_b, gender)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            RETURNING id, provider_a, model_a, provider_b, model_b, domain,
                      prompt_text, audio_a_url, audio_b_url, voice_a, voice_b,
                      gender, created_at
        """
        async with self._pool.connection() as conn:
            async with conn.cursor(row_factory=psycopg.rows.dict_row) as cur:
                await cur.execute(
                    sql,
                    (
                        battle.provider_a,
                        battle.model_a,
                        battle.provider_b,
                        battle.model_b,
                        battle.domain,
                        battle.prompt_text,
                        battle.audio_a_url,
                        battle.audio_b_url,
                        battle.voice_a,
                        battle.voice_b,
                        battle.gender,
                    ),
                )
                row = await cur.fetchone()
                if row is None:  # pragma: no cover — unreachable after INSERT RETURNING
                    raise RuntimeError("INSERT INTO arena.battles returned no row")
            await conn.commit()
        return Battle.model_validate(dict(row))

    async def upsert_vote(
        self,
        *,
        battle_id: UUID,
        outcome: VoteOutcome,
        voter_type: VoterType,
        voter_id: str,
    ) -> Vote:
        """Record a vote, or update the existing one for this identity.

        The schema enforces one vote per ``(battle_id, voter_id)`` (one identity, one
        current vote per battle, regardless of voter_type); ``ON CONFLICT DO UPDATE``
        turns a re-vote into an update of that row (the ``BEFORE UPDATE`` trigger
        refreshes ``updated_at``).
        """
        sql = """
            INSERT INTO arena.votes (battle_id, outcome, voter_type, voter_id)
            VALUES (%s, %s, %s, %s)
            ON CONFLICT (battle_id, voter_id)
            DO UPDATE SET outcome = EXCLUDED.outcome, voter_type = EXCLUDED.voter_type
            RETURNING id, battle_id, outcome, voter_type, voter_id,
                      created_at, updated_at
        """
        async with self._pool.connection() as conn:
            async with conn.cursor(row_factory=psycopg.rows.dict_row) as cur:
                await cur.execute(sql, (battle_id, outcome, voter_type, voter_id))
                row = await cur.fetchone()
                if row is None:  # pragma: no cover — unreachable after UPSERT RETURNING
                    raise RuntimeError("UPSERT arena.votes returned no row")
            await conn.commit()
        return Vote.model_validate(dict(row))

    async def count_battles_by_gender(self) -> dict[Gender, int]:
        """Gendered battle counts, all time, for keeping generation balanced.

        Only gendered rows are counted: pre-migration battles carry NULL and had
        no gender to balance, so including them would skew the deficit the caller
        is trying to close. A gender absent from the result has no battles yet,
        which the caller reads as zero.
        """
        sql = "SELECT gender, count(*) FROM arena.battles WHERE gender IS NOT NULL GROUP BY gender"
        async with (
            self._pool.connection() as conn,
            conn.cursor(row_factory=psycopg.rows.tuple_row) as cur,
        ):
            await cur.execute(sql)
            rows = await cur.fetchall()
        return {Gender(gender): int(count) for gender, count in rows}

    async def count_battles_today(self) -> int:
        """Count battles created since the start of the current UTC day.

        Backs the global daily generation cap. Uses the DB clock (``now()``),
        matching the ``created_at DEFAULT now()`` on the table, so the count and
        the rows it counts share one clock. The window resets at 00:00 UTC.
        """
        sql = (
            "SELECT count(*) FROM arena.battles WHERE created_at >= date_trunc('day', now(), 'UTC')"
        )
        async with (
            self._pool.connection() as conn,
            conn.cursor(row_factory=psycopg.rows.tuple_row) as cur,
        ):
            await cur.execute(sql)
            row = await cur.fetchone()
        return int(row[0]) if row is not None else 0

    async def get_battle(self, battle_id: UUID) -> Battle | None:
        """Return the battle with this id, or ``None`` if it does not exist."""
        sql = """
            SELECT id, provider_a, model_a, provider_b, model_b, domain,
                   prompt_text, audio_a_url, audio_b_url, voice_a, voice_b,
                   gender, created_at
            FROM arena.battles
            WHERE id = %s
        """
        async with (
            self._pool.connection() as conn,
            conn.cursor(row_factory=psycopg.rows.dict_row) as cur,
        ):
            await cur.execute(sql, (battle_id,))
            row = await cur.fetchone()
        return Battle.model_validate(dict(row)) if row is not None else None

    async def list_battles(
        self,
        *,
        domain: str | None = None,
        limit: int | None = 100,
    ) -> list[Battle]:
        """Return battles ordered by creation time, optionally filtered by domain.

        ``limit`` defaults to 100; pass ``None`` for no cap, which the rating
        refit needs so it can map every vote back to its battle.
        """
        clauses: list[LiteralString] = [
            "SELECT id, provider_a, model_a, provider_b, model_b, domain,"
            " prompt_text, audio_a_url, audio_b_url, voice_a, voice_b, gender,"
            " created_at FROM arena.battles",
        ]
        params: list[object] = []
        if domain is not None:
            clauses.append("WHERE domain = %s")
            params.append(domain)
        clauses.append("ORDER BY created_at")
        if limit is not None:
            clauses.append("LIMIT %s")
            params.append(limit)
        sql = "\n".join(clauses)
        async with (
            self._pool.connection() as conn,
            conn.cursor(row_factory=psycopg.rows.dict_row) as cur,
        ):
            await cur.execute(sql, params)
            rows = await cur.fetchall()
        return [Battle.model_validate(dict(row)) for row in rows]

    async def insert_snapshot_board(self, rows: list[LeaderboardSnapshot]) -> int:
        """Persist one leaderboard board atomically; return the row count.

        Every row is inserted in a single transaction with ``computed_at`` left
        to the DB default, so the whole board shares one timestamp and a reader
        taking ``max(computed_at)`` never sees a partial board. An empty board
        (no votes yet) writes nothing.
        """
        if not rows:
            return 0
        sql = """
            INSERT INTO arena.leaderboard_snapshots
                (metric_name, methodology_version, domain, provider, model,
                 rating_elo, rating_bt, ci_low, ci_high, ci_half_width,
                 votes_total, wins, losses, ties, status)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
        """
        params_seq = [
            (
                r.metric_name,
                r.methodology_version,
                r.domain,
                r.provider,
                r.model,
                r.rating_elo,
                r.rating_bt,
                r.ci_low,
                r.ci_high,
                r.ci_half_width,
                r.votes_total,
                r.wins,
                r.losses,
                r.ties,
                r.status,
            )
            for r in rows
        ]
        async with (
            self._pool.connection() as conn,
            conn.transaction(),
            conn.cursor() as cur,
        ):
            await cur.executemany(sql, params_seq)
        return len(rows)

    async def get_latest_ratings(
        self,
        *,
        metric_name: str,
        domain: str,
    ) -> dict[tuple[str, str], PairingRating]:
        """Return the latest board's ratings keyed by ``(provider, model)``.

        Reads the single most recent ``(computed_at, methodology_version)`` board
        for this metric/domain, so two methodology versions never mix. Empty until
        the snapshot job has produced a board — the cold-start signal the pairing
        heuristic falls back to uniform on.
        """
        sql = """
            WITH latest AS (
                SELECT computed_at, methodology_version
                FROM arena.leaderboard_snapshots
                WHERE metric_name = %(metric)s AND domain = %(domain)s
                ORDER BY computed_at DESC, methodology_version DESC
                LIMIT 1
            )
            SELECT s.provider, s.model, s.rating_elo, s.ci_half_width
            FROM arena.leaderboard_snapshots s
            JOIN latest l USING (computed_at, methodology_version)
            WHERE s.metric_name = %(metric)s AND s.domain = %(domain)s
        """
        async with (
            self._pool.connection() as conn,
            conn.cursor(row_factory=psycopg.rows.dict_row) as cur,
        ):
            await cur.execute(sql, {"metric": metric_name, "domain": domain})
            rows = await cur.fetchall()
        return {
            (row["provider"], row["model"]): PairingRating(
                rating_elo=row["rating_elo"],
                ci_half_width=row["ci_half_width"],
            )
            for row in rows
        }

    async def get_cooccurrence_counts(
        self,
    ) -> list[tuple[str, str, str, str, int]]:
        """Per-direction battle counts: ``(prov_a, model_a, prov_b, model_b, n)``.

        Raw ``GROUP BY`` over battles — direction is NOT folded here (the A/B slot
        is randomized at generation), so the caller symmetrizes. Cheap enough to
        run live on every admin load (~105 groups for a 15-model roster).
        """
        sql = """
            SELECT provider_a, model_a, provider_b, model_b, COUNT(*) AS n
            FROM arena.battles
            GROUP BY provider_a, model_a, provider_b, model_b
        """
        async with (
            self._pool.connection() as conn,
            conn.cursor(row_factory=psycopg.rows.dict_row) as cur,
        ):
            await cur.execute(sql)
            rows = await cur.fetchall()
        return [
            (row["provider_a"], row["model_a"], row["provider_b"], row["model_b"], int(row["n"]))
            for row in rows
        ]

    async def get_snapshot_history(
        self,
        *,
        metric_name: str,
        domain: str,
    ) -> list[tuple[datetime, str, str, int, float | None]]:
        """All snapshot points for a board, oldest first.

        ``(computed_at, provider, model, votes_total, ci_half_width)`` across every
        board version for this metric/domain — the convergence view's raw input.
        ``ci_half_width`` may be null (bootstrap produced none); the caller drops
        those points from the line.
        """
        sql = """
            SELECT computed_at, provider, model, votes_total, ci_half_width
            FROM arena.leaderboard_snapshots
            WHERE metric_name = %(metric)s AND domain = %(domain)s
            ORDER BY computed_at
        """
        async with (
            self._pool.connection() as conn,
            conn.cursor(row_factory=psycopg.rows.dict_row) as cur,
        ):
            await cur.execute(sql, {"metric": metric_name, "domain": domain})
            rows = await cur.fetchall()
        return [
            (
                row["computed_at"],
                row["provider"],
                row["model"],
                int(row["votes_total"]),
                None if row["ci_half_width"] is None else float(row["ci_half_width"]),
            )
            for row in rows
        ]

    @asynccontextmanager
    async def snapshot_lock(self) -> AsyncGenerator[bool]:
        """Hold the global snapshot advisory lock; yield whether it was acquired.

        Non-blocking: ``pg_try_advisory_lock`` returns ``False`` at once if another
        run already holds the lock, so the caller can skip instead of queueing.
        The lock is session-scoped — it lives on this one connection and survives
        commits — so the connection is held open for the whole job and released on
        exit. Postgres drops it if the connection dies, so a crashed run never
        wedges the lock.
        """
        async with self._pool.connection() as conn:
            async with conn.cursor(row_factory=psycopg.rows.tuple_row) as cur:
                await cur.execute(_SNAPSHOT_LOCK_ACQUIRE)
                row = await cur.fetchone()
            await conn.commit()
            acquired = bool(row[0]) if row is not None else False
            try:
                yield acquired
            finally:
                if acquired:
                    async with conn.cursor(row_factory=psycopg.rows.tuple_row) as cur:
                        await cur.execute(_SNAPSHOT_LOCK_RELEASE)
                    await conn.commit()

    async def list_votes(
        self,
        *,
        battle_id: UUID | None = None,
        limit: int | None = None,
    ) -> list[Vote]:
        """Return votes ordered by creation time.

        Scope to one battle with ``battle_id``. ``limit`` defaults to ``None``
        (no cap) because the rating refit must see every vote; pass an int to
        bound the result for a paginated caller.
        """
        clauses: list[LiteralString] = [
            "SELECT id, battle_id, outcome, voter_type, voter_id,"
            " created_at, updated_at FROM arena.votes",
        ]
        params: list[object] = []
        if battle_id is not None:
            clauses.append("WHERE battle_id = %s")
            params.append(battle_id)
        clauses.append("ORDER BY created_at")
        if limit is not None:
            clauses.append("LIMIT %s")
            params.append(limit)
        sql = "\n".join(clauses)
        async with (
            self._pool.connection() as conn,
            conn.cursor(row_factory=psycopg.rows.dict_row) as cur,
        ):
            await cur.execute(sql, params)
            rows = await cur.fetchall()
        return [Vote.model_validate(dict(row)) for row in rows]

    async def has_voted(self, *, battle_id: UUID, voter_id: str) -> bool:
        """True if this voter already has a vote on this battle."""
        sql = "SELECT 1 FROM arena.votes WHERE battle_id = %s AND voter_id = %s LIMIT 1"
        async with (
            self._pool.connection() as conn,
            conn.cursor(row_factory=psycopg.rows.tuple_row) as cur,
        ):
            await cur.execute(sql, (battle_id, voter_id))
            return await cur.fetchone() is not None
