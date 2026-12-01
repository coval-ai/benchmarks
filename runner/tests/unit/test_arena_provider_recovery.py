# Copyright 2026 The Coval Benchmarks Authors
# SPDX-License-Identifier: Apache-2.0

"""Reading provider health off the latency probe, against a real Postgres.

Only what the SQL decides is tested here: which tick counts, which rows within it, and
what a read failure does. Classification itself is covered in
``test_arena_provider_health.py``, without a database.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

from pytest_postgresql.factories import postgresql

from coval_bench.arena.provider_health import probe_benched_providers
from coval_bench.db.probe_store import ProbeResult, insert_probe_result
from coval_bench.db.registry_store import NewModel, RegistryStore
from coval_bench.registries import Benchmark
from tests.unit.conftest import apply_migrations, open_pool

recovery_pg = postgresql("pg_proc")

# Verbatim from prod: minimax reports errors in websocket frames, with no status code.
DEAD_KEY_ERROR = "task_failed: [1008] insufficient balance"
_NOW = datetime.now(UTC).replace(microsecond=0)


class _Probes:
    def __init__(self, pool: Any) -> None:
        self.pool = pool
        self.ids: dict[tuple[str, str], int] = {}

    async def add(
        self,
        provider: str,
        model: str,
        error: str | None = None,
        *,
        ago: timedelta = timedelta(0),
        modality: Benchmark = Benchmark.TTS,
        status_code: int | None = None,
    ) -> None:
        """One probe of *provider*/*model* at the tick *ago* before now."""
        key = (provider, model)
        if key not in self.ids:
            new = NewModel(modality=modality, provider=provider, model=model)
            row = await RegistryStore(self.pool).insert_model(
                new, user_id="user_editor", org_id=None, email=None
            )
            self.ids[key] = row.id
        tick = _NOW - ago
        failed = error is not None
        await insert_probe_result(
            self.pool,
            ProbeResult(
                model_id=self.ids[key],
                scheduled_at=tick,
                sent_at=tick,
                ttfa_ms=None if failed else 120.0,
                error=error,
                failure_origin="runner" if failed else None,
                status_code=status_code,
            ),
        )


async def _probes(conn: Any) -> _Probes:
    apply_migrations(conn)
    return _Probes(await open_pool(conn))


async def test_a_tick_with_only_dead_key_failures_benches_the_provider(recovery_pg: Any) -> None:
    probes = await _probes(recovery_pg)
    try:
        await probes.add("minimax", "a", DEAD_KEY_ERROR)
        await probes.add("minimax", "b", "payment required", status_code=402)
        await probes.add("cartesia", "a")
        await probes.add("mixed", "a", DEAD_KEY_ERROR)
        await probes.add("mixed", "b")

        assert await probe_benched_providers(probes.pool) == frozenset({"minimax"})
    finally:
        await probes.pool.close()


async def test_only_the_newest_tick_counts(recovery_pg: Any) -> None:
    """An older success can't excuse a newer failure, and recovery needs no clearing step."""
    probes = await _probes(recovery_pg)
    try:
        await probes.add("minimax", "a", ago=timedelta(hours=1))
        await probes.add("minimax", "a", DEAD_KEY_ERROR, ago=timedelta(minutes=30))
        assert await probe_benched_providers(probes.pool) == frozenset({"minimax"})

        await probes.add("minimax", "a")
        assert await probe_benched_providers(probes.pool) == frozenset()
    finally:
        await probes.pool.close()


async def test_rows_the_query_must_ignore(recovery_pg: Any) -> None:
    """STT probes, stale ticks and rate limits say nothing about a dead TTS key."""
    probes = await _probes(recovery_pg)
    try:
        await probes.add("stt-only", "a", DEAD_KEY_ERROR, modality=Benchmark.STT)
        await probes.add("stale", "a", DEAD_KEY_ERROR, ago=timedelta(days=3))
        await probes.add("rate", "a", "HTTP 429 too many requests")

        assert await probe_benched_providers(probes.pool) == frozenset()
    finally:
        await probes.pool.close()


async def test_a_read_failure_leaves_the_roster_open(recovery_pg: Any) -> None:
    """Failing open costs a swapped battle; failing closed would cost every battle."""
    probes = await _probes(recovery_pg)
    await probes.pool.close()

    assert await probe_benched_providers(probes.pool) == frozenset()
