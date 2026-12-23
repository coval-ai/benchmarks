# Copyright 2026 The Coval Benchmarks Authors
# SPDX-License-Identifier: Apache-2.0
"""Replacing stored S2S runs: the swap on real Postgres, and the per-run decision."""

from __future__ import annotations

from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import httpx
import psycopg
import psycopg.rows
import pytest
from alembic import command as alembic_command
from alembic.config import Config as AlembicConfig
from psycopg_pool import AsyncConnectionPool
from pytest_postgresql.factories import postgresql

from coval_bench.config import ScenarioCovalIds, Settings
from coval_bench.db.models import (
    Benchmark,
    MetricEvaluation,
    MetricExecutor,
    MetricValue,
    Observation,
    ObservationSourceKind,
    ObservationStatus,
    ProcessingStatus,
    RunStatus,
)
from coval_bench.db.writer import RunWriter
from coval_bench.registries import Metric
from coval_bench.registries.metrics import MetricValueRole
from coval_bench.s2s import reimport as reimport_module
from coval_bench.s2s.conditions import condition_for
from coval_bench.s2s.coval_runs import CovalRun
from coval_bench.s2s.reimport import (
    Candidate,
    StoredRun,
    SwapRefused,
    coval_rows,
    coval_run_summary,
    decide,
    discard_run,
    scenario_agents,
    stored_runs,
    swap_runs,
)
from coval_bench.s2s.specs import AgentSpec

pg_conn = postgresql("pg_proc")
_INI_PATH = Path(__file__).parents[2] / "alembic.ini"
_NOW = datetime(2026, 11, 8, tzinfo=UTC)
_SHA = "a" * 64
_METRICS = (Metric.CALL_LENGTH, Metric.CHARACTER_ERROR_RATE)
_NAMED = frozenset(str(m) for m in _METRICS)
_ALL = frozenset({"V2V", "CallLength", "CharacterErrorRate"})


def _dsn(conn: psycopg.Connection[Any]) -> str:
    info = conn.info
    auth = f"{info.user}:{info.password}@" if info.password else f"{info.user}@"
    return (
        f"postgresql://{auth}{info.host or 'localhost'}:{info.port or 5432}/{info.dbname or 'test'}"
    )


async def _pool(conn: psycopg.Connection[Any]) -> AsyncConnectionPool[Any]:
    config = AlembicConfig(str(_INI_PATH))
    config.set_main_option(
        "sqlalchemy.url", _dsn(conn).replace("postgresql://", "postgresql+psycopg://")
    )
    config.attributes["allow_metric_code_cleanup"] = True
    alembic_command.upgrade(config, "head")
    pool: AsyncConnectionPool[Any] = AsyncConnectionPool(
        conninfo=_dsn(conn), open=False, kwargs={"row_factory": psycopg.rows.dict_row}
    )
    await pool.open()
    return pool


async def _stored_run(
    writer: RunWriter,
    coval_run_id: str,
    calls: int,
    *,
    provider: str = "vapi",
    metrics: tuple[Metric, ...] = _METRICS,
) -> int:
    run = await writer.start_run(
        dataset_id="s2s-id-roulette-quiet-room-v1", dataset_sha256=_SHA, scheduled_at=_NOW
    )
    assert run.id is not None
    for i in range(calls):
        await _call(writer, run.id, f"{coval_run_id}/s{i}", provider=provider, metrics=metrics)
    await writer.finish_run(run.id, status=RunStatus.SUCCEEDED)
    return run.id


async def _call(
    writer: RunWriter,
    run_id: int,
    sample_id: str,
    *,
    provider: str = "vapi",
    metrics: tuple[Metric, ...] = _METRICS,
) -> None:
    observation = await writer.insert_observation(
        Observation(
            run_id=run_id,
            dataset_id="s2s-id-roulette-quiet-room-v1",
            dataset_sha256=_SHA,
            sample_id=sample_id,
            provider=provider,
            model="pinned",
            benchmark=Benchmark.S2S,
            source_kind=ObservationSourceKind.CONVERSATION_AUDIO,
            status=ObservationStatus.SUCCEEDED,
        )
    )
    assert observation.id is not None
    for metric in metrics:
        queued = await writer.insert_metric_evaluation(
            MetricEvaluation(
                observation_id=observation.id,
                metric_type=str(metric),
                metric_version="v1",
                executor=MetricExecutor.INLINE,
                status=ProcessingStatus.QUEUED,
            )
        )
        assert queued.id is not None
        await writer.start_metric_evaluation_exact(queued.id, started_at=_NOW)
        await writer.fail_metric_evaluation_exact(
            queued.id, started_at=_NOW, finished_at=_NOW, error="no value"
        )


async def _count(pool: AsyncConnectionPool[Any], sql: str) -> int:
    async with pool.connection() as conn, conn.cursor() as cur:
        await cur.execute(sql)
        row = await cur.fetchone()
        assert row is not None
        return int(row["count"])


@pytest.mark.asyncio
async def test_swap_deletes_exactly_the_replaced_runs(pg_conn: psycopg.Connection[Any]) -> None:
    pool = await _pool(pg_conn)
    try:
        writer = RunWriter(pool)
        old = await _stored_run(writer, "R1", calls=2)
        new = await _stored_run(writer, "R1", calls=3)
        other = await _stored_run(writer, "R2", calls=1)
        stored = await stored_runs(pool, "vapi", "R1")
        assert {run_id: run.calls for run_id, run in stored.items()} == {old: 2, new: 3}

        await swap_runs(
            pool,
            provider="vapi",
            coval_run_id="R1",
            keep=new,
            replace={old: stored[old]},
            named=_NAMED,
        )

        assert await stored_runs(pool, "vapi", "R1") == {new: stored[new]}
        assert set(await stored_runs(pool, "vapi", "R2")) == {other}
        assert await _count(pool, "SELECT count(*) FROM benchmarks_v2.runs") == 2
        assert await _count(pool, "SELECT count(*) FROM benchmarks_v2.metric_evaluations") == 8
    finally:
        await pool.close()


@pytest.mark.asyncio
async def test_swap_keeps_the_old_run_when_the_new_one_holds_a_wrong_value(
    pg_conn: psycopg.Connection[Any],
) -> None:
    pool = await _pool(pg_conn)
    try:
        writer = RunWriter(pool)
        old = await _stored_run(writer, "R1", calls=2)
        new = await _stored_run(writer, "R1", calls=2)
        stored = await stored_runs(pool, "vapi", "R1")
        unscored: dict[str, dict[str, float | None]] = {
            metric: {"R1/s0": None, "R1/s1": None} for metric in _NAMED
        }
        scored = {**unscored, "CallLength": {"R1/s0": None, "R1/s1": 60.0}}

        with pytest.raises(SwapRefused, match=r"CallLength \(1 calls\)"):
            await swap_runs(
                pool,
                provider="vapi",
                coval_run_id="R1",
                keep=new,
                replace={old: stored[old]},
                named=_NAMED,
                expected=scored,
            )
        assert await stored_runs(pool, "vapi", "R1") == stored

        await swap_runs(
            pool,
            provider="vapi",
            coval_run_id="R1",
            keep=new,
            replace={old: stored[old]},
            named=_NAMED,
            expected=unscored,
        )
        assert await stored_runs(pool, "vapi", "R1") == {new: stored[new]}
    finally:
        await pool.close()


@pytest.mark.asyncio
async def test_swap_changes_nothing_when_the_old_rows_moved(
    pg_conn: psycopg.Connection[Any],
) -> None:
    pool = await _pool(pg_conn)
    try:
        writer = RunWriter(pool)
        old = await _stored_run(writer, "R1", calls=2)
        new = await _stored_run(writer, "R1", calls=3)
        planned = await stored_runs(pool, "vapi", "R1")
        await _call(writer, old, "R1/late")

        with pytest.raises(SwapRefused, match="changed since they were counted"):
            await swap_runs(
                pool,
                provider="vapi",
                coval_run_id="R1",
                keep=new,
                replace={old: planned[old]},
                named=_NAMED,
            )

        assert set(await stored_runs(pool, "vapi", "R1")) == {old, new}
    finally:
        await pool.close()


@pytest.mark.asyncio
async def test_swap_refuses_to_replace_the_kept_run(pg_conn: psycopg.Connection[Any]) -> None:
    pool = await _pool(pg_conn)
    try:
        writer = RunWriter(pool)
        run = await _stored_run(writer, "R1", calls=1)
        stored = await stored_runs(pool, "vapi", "R1")
        with pytest.raises(SwapRefused):
            await swap_runs(
                pool, provider="vapi", coval_run_id="R1", keep=run, replace=stored, named=_NAMED
            )
        with pytest.raises(SwapRefused):
            await swap_runs(
                pool, provider="vapi", coval_run_id="R1", keep=run, replace={}, named=_NAMED
            )
        assert set(await stored_runs(pool, "vapi", "R1")) == {run}
    finally:
        await pool.close()


def _run(run_id: int, rows: dict[str, int], value: float = 1.0) -> StoredRun:
    return StoredRun(
        run_id=run_id,
        calls=max(rows.values()),
        counts={(metric, "succeeded"): n for metric, n in rows.items()},
        values={metric: {f"R1/s{i}": value for i in range(n)} for metric, n in rows.items()},
    )


def _now(rows: dict[str, int], value: float = 1.0) -> dict[str, dict[str, float | None]]:
    return {metric: {f"R1/s{i}": value for i in range(n)} for metric, n in rows.items()}


_FULL = {"CallLength": 3, "CharacterErrorRate": 3}
_CUT = {"CallLength": 3, "CharacterErrorRate": 2}


@pytest.mark.parametrize(
    ("stored", "rows_now", "action"),
    [
        ({}, _FULL, "refuse"),
        ({1: _run(1, _CUT)}, None, "refuse"),
        ({1: _run(1, _CUT)}, {"CallLength": 3}, "refuse"),
        ({1: _run(1, {"CallLength": 3})}, _FULL, "refuse"),
        ({1: _run(1, _CUT)}, _FULL, "replace"),
        ({1: _run(1, _FULL)}, _FULL, "unchanged"),
        ({1: _run(1, _CUT), 2: _run(2, _FULL)}, _FULL, "finish"),
        ({1: _run(1, _CUT), 2: _run(2, _CUT)}, _FULL, "replace"),
    ],
)
def test_decide(stored: dict[int, StoredRun], rows_now: dict[str, int] | None, action: str) -> None:
    assert decide(stored, _NAMED, None if rows_now is None else _now(rows_now))[0] == action


def test_decide_replaces_a_run_whose_values_coval_rescored() -> None:
    assert decide({1: _run(1, _FULL, value=533.3)}, _NAMED, _now(_FULL, value=362.5)) == (
        "replace",
        "values differ from Coval on CallLength (3 calls), CharacterErrorRate (3 calls)",
    )
    stale, fresh = _run(1, _FULL, value=533.3), _run(2, _FULL, value=362.5)
    assert decide({1: stale, 2: fresh}, _NAMED, _now(_FULL, value=362.5))[0] == "finish"
    assert decide({1: fresh, 2: stale}, _NAMED, _now(_FULL, value=362.5))[0] == "replace"


def test_decide_counts_a_call_that_gained_or_lost_its_value() -> None:
    scored = {"V2V": {"R1/s0": 400.0, "R1/s1": 362.5}}
    unscored: dict[str, dict[str, float | None]] = {"V2V": {"R1/s0": 400.0, "R1/s1": None}}
    named = frozenset({"V2V"})
    counts: dict[tuple[str, str], int] = {("V2V", "succeeded"): 1, ("V2V", "failed"): 1}
    failed = StoredRun(run_id=1, calls=2, counts=counts, values={"V2V": {"R1/s0": 400.0}})

    assert decide({1: failed}, named, scored) == (
        "replace",
        "values differ from Coval on V2V (1 calls)",
    )
    assert decide({1: failed}, named, unscored)[0] == "unchanged"


@pytest.mark.asyncio
async def test_swap_refuses_a_new_run_missing_a_named_metric(
    pg_conn: psycopg.Connection[Any],
) -> None:
    pool = await _pool(pg_conn)
    try:
        writer = RunWriter(pool)
        old = await _stored_run(writer, "R1", calls=2)
        new = await _stored_run(writer, "R1", calls=3, metrics=(Metric.CALL_LENGTH,))
        stored = await stored_runs(pool, "vapi", "R1")
        with pytest.raises(SwapRefused, match="not every named metric"):
            await swap_runs(
                pool,
                provider="vapi",
                coval_run_id="R1",
                keep=new,
                replace={old: stored[old]},
                named=_NAMED,
            )
        assert set(await stored_runs(pool, "vapi", "R1")) == {old, new}
    finally:
        await pool.close()


@pytest.mark.asyncio
async def test_discard_removes_only_the_new_run(pg_conn: psycopg.Connection[Any]) -> None:
    pool = await _pool(pg_conn)
    try:
        writer = RunWriter(pool)
        old = await _stored_run(writer, "R1", calls=2)
        new = await _stored_run(writer, "R1", calls=3)
        mixed = await _stored_run(writer, "R1", calls=1)
        await _call(writer, mixed, "R2/s0")

        await discard_run(pool, provider="vapi", coval_run_id="R1", run_id=new)
        with pytest.raises(SwapRefused, match="other runs' rows"):
            await discard_run(pool, provider="vapi", coval_run_id="R1", run_id=mixed)

        assert set(await stored_runs(pool, "vapi", "R1")) == {old, mixed}
    finally:
        await pool.close()


def _candidate(dataset_id: str) -> Candidate:
    return Candidate(
        spec=AgentSpec(
            provider="vapi",
            model="pinned",
            agent_id="A",
            metric_ids={
                Metric.V2V: "lat",
                Metric.CALL_LENGTH: "len",
                Metric.CHARACTER_ERROR_RATE: "cer",
            },
            uses_shared_metrics=False,
        ),
        coval_run=CovalRun(run_id="R1", create_time=_NOW),
        dataset_id=dataset_id,
        dataset_sha256=_SHA,
        condition=condition_for(dataset_id),
    )


def _client(
    metrics: dict[str, Any],
    output_ids: list[str],
    calls: dict[str, list[dict[str, Any]]] | None = None,
    seen: list[str] | None = None,
) -> httpx.AsyncClient:
    body = {"run": {"results": {"metrics": metrics, "output_ids": output_ids}}}

    def handler(request: httpx.Request) -> httpx.Response:
        if seen is not None:
            seen.append(request.url.path)
        if request.url.path.startswith("/simulations/"):
            call = request.url.path.split("/")[2]
            return httpx.Response(200, json={"metrics": (calls or {})[call]})
        return httpx.Response(200, json=body)

    return httpx.AsyncClient(transport=httpx.MockTransport(handler), base_url="https://coval.test")


def _values(*ids: str, value: float = 1.0) -> dict[str, Any]:
    return {"values": [{"simulation_output_id": i, "value": value} for i in ids]}


@pytest.mark.asyncio
async def test_coval_rows_follows_ingest_including_failed_latency_rows() -> None:
    candidate = _candidate("s2s-id-roulette-quiet-room-v1")
    metrics = {
        "lat": _values("s1", "s2"),
        "len": _values("s1", "s2", "s3", value=60.0),
        "cer": _values("s1", "s2", "s3", value=0.1),
    }
    named = frozenset({"V2V", "CallLength", "CharacterErrorRate"})
    async with _client(metrics, ["s1", "s2", "s3"]) as client:
        run, rescored = await coval_run_summary(client, candidate, _ALL)
    rows = coval_rows(candidate, run, named)
    assert rescored == 0
    assert rows is not None
    assert rows["V2V"] == {"R1/s1": 1000.0, "R1/s2": 1000.0, "R1/s3": None}
    counts = {metric: len(per_call) for metric, per_call in rows.items()}
    if candidate.condition.required is Metric.V2V:
        assert counts == {"V2V": 3, "CallLength": 2, "CharacterErrorRate": 2}
    else:
        assert counts == {"V2V": 3, "CallLength": 3, "CharacterErrorRate": 3}
    async with _client({}, ["s1"]) as client:
        run, _ = await coval_run_summary(client, candidate, _ALL)
    assert coval_rows(candidate, run, named) is None


def _scored(call: str, *values: float) -> list[dict[str, Any]]:
    return [{"simulation_output_id": call, "value": value} for value in values]


@pytest.mark.asyncio
async def test_a_rescored_call_keeps_only_its_current_value() -> None:
    candidate = _candidate("s2s-id-roulette-quiet-room-v1")
    metrics = {
        "lat": {
            "metric_name": "Latency",
            "values": [*_scored("s1", 0.5333, 0.3625, 0.3625), *_scored("s2", 0.9)],
        },
        "len": _values("s1", "s2", value=60.0),
        "cer": _values("s1", "s2", value=0.1),
    }
    calls = {"s1": [{"metric_id": "lat", "value": 0.3625}, {"metric_id": "len", "value": 60.0}]}
    seen: list[str] = []
    async with _client(metrics, ["s1", "s2"], calls, seen) as client:
        run, rescored = await coval_run_summary(client, candidate, _ALL)

    assert rescored == 1
    assert seen == ["/runs/R1", "/simulations/s1/metrics"]
    latency = run["results"]["metrics"]["lat"]
    assert latency["metric_name"] == "Latency"
    assert latency["values"] == [*_scored("s1", 0.3625), *_scored("s2", 0.9)]
    assert run["results"]["metrics"]["len"] == metrics["len"]
    rows = coval_rows(candidate, run, frozenset({"V2V", "CallLength", "CharacterErrorRate"}))
    assert rows is not None
    assert rows["V2V"] == {"R1/s1": 362.5, "R1/s2": 900.0}


@pytest.mark.asyncio
async def test_a_rescored_call_with_no_current_value_loses_its_latency() -> None:
    candidate = _candidate("s2s-id-roulette-quiet-room-v1")
    metrics = {
        "lat": {"values": [*_scored("s1", 0.5333, 0.5333), *_scored("s2", 0.9)]},
        "len": _values("s1", "s2", value=60.0),
        "cer": _values("s1", "s2", value=0.1),
    }
    calls = {"s1": [{"metric_id": "lat", "value": None, "status": "SKIPPED"}]}
    async with _client(metrics, ["s1", "s2"], calls) as client:
        run, _ = await coval_run_summary(client, candidate, _ALL)

    assert run["results"]["metrics"]["lat"]["values"] == _scored("s2", 0.9)
    rows = coval_rows(candidate, run, frozenset({"V2V", "CallLength", "CharacterErrorRate"}))
    assert rows is not None
    assert rows["V2V"] == {"R1/s1": None, "R1/s2": 900.0}


@pytest.mark.parametrize(
    "current",
    [
        [{"metric_id": "lat", "value": 0.7}],
        [{"metric_id": "lat", "value": None, "status": "IN_PROGRESS"}],
        [{"metric_id": "len", "value": 60.0}],
        [{"metric_id": "lat", "value": 0.3625}, {"metric_id": "lat", "value": 0.5333}],
    ],
)
@pytest.mark.asyncio
async def test_a_rescored_call_coval_cannot_settle_is_refused(
    current: list[dict[str, Any]],
) -> None:
    candidate = _candidate("s2s-id-roulette-quiet-room-v1")
    metrics = {"lat": {"values": _scored("s1", 0.5333, 0.3625)}, "len": _values("s1")}
    async with _client(metrics, ["s1"], {"s1": current}) as client:
        with pytest.raises(ValueError, match="s1"):
            await coval_run_summary(client, candidate, _ALL)


@pytest.mark.asyncio
async def test_stored_runs_carry_each_calls_value(pg_conn: psycopg.Connection[Any]) -> None:
    pool = await _pool(pg_conn)
    try:
        writer = RunWriter(pool)
        run = await writer.start_run(
            dataset_id="s2s-id-roulette-quiet-room-v1", dataset_sha256=_SHA, scheduled_at=_NOW
        )
        assert run.id is not None
        await _call(writer, run.id, "R1/s0", metrics=(Metric.CHARACTER_ERROR_RATE,))
        await _call(writer, run.id, "R1/s1", metrics=(Metric.CHARACTER_ERROR_RATE,))
        for sample, value in (("R1/s0", 61.5), ("R1/s1", 70.0)):
            async with pool.connection() as conn, conn.cursor() as cur:
                await cur.execute(
                    "SELECT id FROM benchmarks_v2.benchmark_observations WHERE sample_id = %s",
                    (sample,),
                )
                row = await cur.fetchone()
            assert row is not None
            queued = await writer.insert_metric_evaluation(
                MetricEvaluation(
                    observation_id=row["id"],
                    metric_type=str(Metric.CALL_LENGTH),
                    metric_version="v1",
                    executor=MetricExecutor.INLINE,
                    status=ProcessingStatus.QUEUED,
                )
            )
            assert queued.id is not None
            await writer.start_metric_evaluation_exact(queued.id, started_at=_NOW)
            await writer.complete_metric_evaluation(
                queued.id,
                values=[
                    MetricValue(
                        metric_evaluation_id=queued.id,
                        value_key="primary",
                        unit="seconds",
                        value=value,
                        value_role=MetricValueRole.PRIMARY,
                    )
                ],
                finished_at=_NOW,
            )
        await writer.finish_run(run.id, status=RunStatus.SUCCEEDED)

        stored = await stored_runs(pool, "vapi", "R1")

        assert stored[run.id].values == {"CallLength": {"R1/s0": 61.5, "R1/s1": 70.0}}
        assert stored[run.id].rows == {"CallLength": 2, "CharacterErrorRate": 2}
    finally:
        await pool.close()


@pytest.mark.asyncio
async def test_swap_refuses_an_old_run_holding_another_coval_run(
    pg_conn: psycopg.Connection[Any],
) -> None:
    pool = await _pool(pg_conn)
    try:
        writer = RunWriter(pool)
        old = await _stored_run(writer, "R1", calls=2)
        await _call(writer, old, "R2/s0")
        new = await _stored_run(writer, "R1", calls=3)
        stored = await stored_runs(pool, "vapi", "R1")
        with pytest.raises(SwapRefused, match="also hold other runs' rows"):
            await swap_runs(
                pool,
                provider="vapi",
                coval_run_id="R1",
                keep=new,
                replace={old: stored[old]},
                named=_NAMED,
            )
        assert set(await stored_runs(pool, "vapi", "R2")) == {old}
    finally:
        await pool.close()


def _scenario_settings() -> Settings:
    return Settings.model_construct(
        coval_s2s_latency_metric_id="LAT",
        coval_s2s_instruction_metric_id=None,
        coval_s2s_interruption_metric_id="INT",
        coval_s2s_call_length_metric_id="LEN",
        coval_s2s_scenarios={
            "workflow-bank": ScenarioCovalIds(
                test_set_id="TSW", agents={"prism": "W1"}, workflow_metric_id="WF"
            ),
        },
    )


def test_scenario_agents_carry_the_metric_ids_the_fetch_reads() -> None:
    agents = scenario_agents(_scenario_settings(), [], "workflow-bank")

    assert {agent.family for agent in agents} == {"s2s-workflow-bank"}
    rime = next(agent for agent in agents if agent.model == "prism")
    assert (rime.agent_id, rime.test_set_id) == ("W1", "TSW")
    assert rime.metric_ids == {
        Metric.V2V: "LAT",
        Metric.INTERRUPTION_RATE: "INT",
        Metric.CALL_LENGTH: "LEN",
        Metric.WORKFLOW_ADHERENCE: "WF",
    }


def test_decide_refuses_a_change_outside_the_metrics_allowed_to_change() -> None:
    stored = {1: _run(1, _FULL, value=533.3)}
    fresh = {**_now(_FULL, value=533.3), "CallLength": _now(_FULL, value=362.5)["CallLength"]}

    assert decide(stored, _NAMED, fresh, frozenset({"CallLength"}))[0] == "replace"
    assert decide(stored, _NAMED, fresh, frozenset({"CharacterErrorRate"})) == (
        "refuse",
        "['CallLength'] differ from Coval too, beyond ['CharacterErrorRate']",
    )
    assert decide({1: _run(1, _CUT)}, _NAMED, _now(_FULL), frozenset({"CallLength"}))[0] == "refuse"
    assert decide(stored, _NAMED, _now(_FULL, value=533.3), frozenset({"CallLength"}))[0] == (
        "unchanged"
    )


async def _reimport(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    *,
    stored: list[dict[int, StoredRun]],
    apply: bool,
    may_change: frozenset[str] | None = None,
) -> tuple[int, AsyncMock, str]:
    """Run the command over one rescored Coval run against stubs for Coval, storage and the swap."""
    candidate = _candidate("s2s-id-roulette-quiet-room-v1")
    metrics = {
        "lat": {"values": [*_scored("s0", 0.5333, 0.3625), *_scored("s1", 0.9)]},
        "len": _values("s0", "s1", value=60.0),
        "cer": _values("s0", "s1", value=0.1),
    }
    calls = {"s0": [{"metric_id": "lat", "value": 0.3625}]}

    @asynccontextmanager
    async def pool(_settings: Any) -> Any:
        yield object()

    applied = AsyncMock(return_value="replaced by run 2 (succeeded)")
    writer = MagicMock()
    writer.preflight_required_capture_schema = AsyncMock()
    writer.refresh_window_views = AsyncMock(return_value="published")
    monkeypatch.setattr(
        reimport_module, "coval_client", lambda _settings: _client(metrics, ["s0", "s1"], calls)
    )
    monkeypatch.setattr(reimport_module, "lifespan_pool", pool)
    monkeypatch.setattr(reimport_module, "fetch_models", AsyncMock(return_value=[]))
    monkeypatch.setattr(reimport_module, "scenario_agents", lambda *_args: [candidate.spec])
    monkeypatch.setattr(reimport_module, "find_candidates", AsyncMock(return_value=[candidate]))
    monkeypatch.setattr(reimport_module, "stored_runs", AsyncMock(side_effect=stored))
    monkeypatch.setattr(reimport_module, "RunWriter", lambda _pool: writer)
    monkeypatch.setattr(reimport_module.storage, "Client", MagicMock(return_value=object()))
    monkeypatch.setattr(reimport_module, "preflight_capture_storage", MagicMock())
    monkeypatch.setattr(reimport_module, "_apply", applied)
    problems = await reimport_module.reimport(
        scenario="id-roulette",
        since=_NOW,
        until=None,
        provider=None,
        room=None,
        coval_run_ids=frozenset(),
        metrics=frozenset({"V2V", "CallLength", "CharacterErrorRate"}),
        may_change=may_change,
        apply=apply,
        settings=Settings.model_construct(benchmark_artifact_bucket="b"),
    )
    return problems, applied, capsys.readouterr().out


def _stored_latency(run_id: int, first_call_ms: float, call_length: float = 60.0) -> StoredRun:
    names = ("V2V", "CallLength", "CharacterErrorRate")
    return StoredRun(
        run_id=run_id,
        calls=2,
        counts={(metric, "succeeded"): 2 for metric in names},
        values={
            "V2V": {"R1/s0": first_call_ms, "R1/s1": 900.0},
            "CallLength": {"R1/s0": call_length, "R1/s1": call_length},
            "CharacterErrorRate": {"R1/s0": 10.0, "R1/s1": 10.0},
        },
    )


@pytest.mark.asyncio
async def test_a_dry_run_reports_the_rescored_run_and_writes_nothing(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    problems, applied, out = await _reimport(
        monkeypatch, capsys, stored=[{1: _stored_latency(1, 533.3)}], apply=False
    )

    assert problems == 0
    applied.assert_not_awaited()
    assert "replace (values differ from Coval on V2V (1 calls))" in out
    assert "1 rescored calls read one by one" in out


@pytest.mark.asyncio
async def test_apply_imports_the_summary_the_verdict_was_made_on(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    problems, applied, _ = await _reimport(
        monkeypatch,
        capsys,
        stored=[{1: _stored_latency(1, 533.3)}, {2: _stored_latency(2, 362.5)}],
        apply=True,
        may_change=frozenset({"V2V"}),
    )

    assert problems == 0
    assert applied.await_args is not None
    summary = applied.await_args.kwargs["run_summary"]
    assert summary["results"]["metrics"]["lat"]["values"] == [
        *_scored("s0", 0.3625),
        *_scored("s1", 0.9),
    ]


@pytest.mark.asyncio
async def test_apply_fails_when_the_stored_rows_still_differ_after_the_swap(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    problems, _, out = await _reimport(
        monkeypatch,
        capsys,
        stored=[{1: _stored_latency(1, 533.3)}, {2: _stored_latency(2, 533.3)}],
        apply=True,
    )

    assert problems == 1
    assert "the stored rows still differ from Coval" in out


@pytest.mark.asyncio
async def test_apply_leaves_a_run_alone_when_another_metric_would_change(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    problems, applied, out = await _reimport(
        monkeypatch,
        capsys,
        stored=[{1: _stored_latency(1, 533.3, call_length=55.0)}],
        apply=True,
        may_change=frozenset({"V2V"}),
    )

    assert problems == 1
    applied.assert_not_awaited()
    assert "refuse (['CallLength'] differ from Coval too, beyond ['V2V'])" in out


@pytest.mark.asyncio
async def test_a_metric_the_reimport_does_not_name_is_left_as_coval_lists_it() -> None:
    candidate = _candidate("s2s-id-roulette-quiet-room-v1")
    metrics = {"lat": {"values": _scored("s1", 0.5333, 0.3625)}, "len": _values("s1")}
    seen: list[str] = []
    async with _client(metrics, ["s1"], {}, seen) as client:
        run, rescored = await coval_run_summary(client, candidate, frozenset({"CallLength"}))

    assert (rescored, seen) == (0, ["/runs/R1"])
    assert run["results"]["metrics"] == metrics


def test_decide_allows_a_coval_run_stored_across_two_rows() -> None:
    older = StoredRun(
        run_id=1,
        calls=3,
        counts={("CallLength", "succeeded"): 3},
        values={"CallLength": {f"R1/s{i}": 1.0 for i in range(3)}},
    )
    newer = StoredRun(
        run_id=2,
        calls=3,
        counts={("CharacterErrorRate", "succeeded"): 3},
        values={"CharacterErrorRate": {f"R1/s{i}": 533.3 for i in range(3)}},
    )
    fresh = {**_now(_FULL), "CharacterErrorRate": _now(_FULL, value=362.5)["CharacterErrorRate"]}

    assert decide({1: older, 2: newer}, _NAMED, fresh, frozenset({"CharacterErrorRate"}))[0] == (
        "replace"
    )
    assert decide({1: older, 2: newer}, _NAMED, fresh, frozenset({"CallLength"}))[0] == "refuse"


def test_scenario_agents_leave_out_the_shared_ids_an_agent_opts_out_of(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    own = AgentSpec(
        provider="rime",
        model="prism",
        agent_id="W1",
        family="s2s-workflow-bank",
        metric_ids={Metric.V2V: "OWN"},
        uses_shared_metrics=False,
    )
    monkeypatch.setattr(reimport_module, "scenario_specs", lambda _settings: (own,))

    (agent,) = scenario_agents(_scenario_settings(), [], "workflow-bank")

    assert agent.metric_ids == {Metric.V2V: "OWN"}
