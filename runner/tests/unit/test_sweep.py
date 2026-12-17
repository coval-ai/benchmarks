# Copyright 2026 The Coval Benchmarks Authors
# SPDX-License-Identifier: Apache-2.0

"""Sweeps against PostgreSQL, with a fake provider and dataset."""

from __future__ import annotations

import wave
from collections.abc import Callable
from contextlib import asynccontextmanager
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
from opentelemetry.sdk.metrics.export import InMemoryMetricReader, NumberDataPoint
from pydantic import SecretStr
from pytest_postgresql.factories import postgresql
from structlog.testing import capture_logs

from coval_bench import telemetry
from coval_bench.config import Settings
from coval_bench.db.model_lock import model_claim
from coval_bench.db.registry_store import NewModel, RegistryStore
from coval_bench.db.sweep_store import Score, store_scores
from coval_bench.providers.base import TranscriptionResult, TTSResult
from coval_bench.registries import Benchmark, Gender, Metric, Source, Voice
from coval_bench.runner import sweep
from tests.unit.conftest import apply_migrations, open_pool

pg_conn = postgresql("pg_proc")

_SETTINGS = cast(Settings, SimpleNamespace(typesafe_api_key=None))
_ONLY = frozenset({"acme/fast-1"})


async def _pool_with_model(conn: Any) -> Any:
    apply_migrations(conn)
    pool = await open_pool(conn)
    new = NewModel(modality=Benchmark.STT, provider="acme", model="fast-1")
    await RegistryStore(pool).insert_model(new, user_id="user_editor", org_id=None, email=None)
    return pool


def _wire(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    pool: Any,
    versions: dict[str, str],
    transcribe: Callable[[int], Any] = lambda _n: "hello world",
) -> list[int]:
    """Datasets of two clips each, both with the reference "hello world". *transcribe*
    gets the call number and returns the transcript, or an exception to raise."""
    calls: list[int] = []
    path = tmp_path / "clip.wav"
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(16000)
        wav.writeframes(b"\x00\x00" * 1600)
    clip = SimpleNamespace(path=path, duration_sec=0.1, speech_end_offset_ms=250.0)
    items = [
        SimpleNamespace(sample_id=name, path=f"audio/{name}.wav", transcript="hello world")
        for name in ("s1", "s2")
    ]

    class Provider:
        def __init__(self, settings: Any, model: str) -> None:
            pass

        async def measure_ttft(self, *args: Any) -> TranscriptionResult:
            calls.append(len(calls) + 1)
            outcome = transcribe(calls[-1])
            if isinstance(outcome, BaseException):
                raise outcome
            return TranscriptionResult(
                provider="acme",
                ttft_seconds=0.2,
                audio_to_final_seconds=0.5,
                complete_transcript=outcome,
            )

    @asynccontextmanager
    async def fake_pool(_settings: Any) -> Any:
        yield pool

    async def nothing() -> None:
        return None

    monkeypatch.setattr(sweep, "lifespan_pool", fake_pool)
    monkeypatch.setattr(sweep, "SWEEP_STT_DATASETS", tuple(versions))
    monkeypatch.setattr(
        sweep,
        "dataset_manifest",
        lambda dataset_id: SimpleNamespace(version=versions[dataset_id], items=items),
    )
    monkeypatch.setattr(sweep, "stt_item_fetcher", lambda _dataset_id, settings: lambda _raw: clip)
    monkeypatch.setattr(sweep, "_get_stt_providers", lambda: {"acme": Provider})
    monkeypatch.setattr(sweep, "_close_http_clients", nothing)
    return calls


async def _run(max_minutes: float = 1, kind: sweep.Kind = "stt") -> sweep.SweepSummary:
    return await sweep.run_sweeps(
        settings=_SETTINGS, kind=kind, only=_ONLY, max_minutes=max_minutes
    )


def _query(conn: Any, sql: str) -> list[Any]:
    conn.autocommit = True
    return list(conn.execute(sql).fetchall())


_SWEEPS = (
    "SELECT model_version, dataset_id, dataset_version, completed_at IS NOT NULL"
    " FROM benchmarks_v2.sweeps ORDER BY id"
)
_RESULTS = "SELECT sample_id, transcript FROM benchmarks_v2.sweep_results ORDER BY id"
_QUEUE = (
    "SELECT sample_id, tries_left, last_error FROM benchmarks_v2.sweep_queue"
    " ORDER BY sweep_id, sample_id"
)


async def test_a_run_opens_one_sweep_per_dataset_queues_its_items_and_a_rerun_opens_none(
    pg_conn: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    pool = await _pool_with_model(pg_conn)
    try:
        _wire(monkeypatch, tmp_path, pool, {"ds-1": "1.0.0", "ds-2": "1.0.0"})
        first = await _run(max_minutes=0)
        second = await _run(max_minutes=0)
    finally:
        await pool.close()

    assert (first.models, first.opened, second.opened) == (1, 2, 0)
    assert _query(pg_conn, _SWEEPS) == [(1, "ds-1", "1.0.0", False), (1, "ds-2", "1.0.0", False)]
    assert _query(pg_conn, _QUEUE) == [("s1", 3, None), ("s2", 3, None)] * 2


async def test_a_dedicated_model_or_one_with_quality_off_is_swept_only_when_it_is_named(
    pg_conn: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    swept = (
        "SELECT count(*) FROM benchmarks_v2.sweeps s"
        " JOIN benchmarks_v2.models m ON m.id = s.model_id WHERE m.model IN ('boxed-1', 'quiet-1')"
    )
    pool = await _pool_with_model(pg_conn)
    try:
        boxed = NewModel(
            modality=Benchmark.STT,
            provider="acme",
            model="boxed-1",
            source=Source.DEDICATED_INFERENCE,
        )
        quiet = NewModel(modality=Benchmark.STT, provider="acme", model="quiet-1", quality=False)
        for new in (boxed, quiet):
            await RegistryStore(pool).insert_model(new, user_id="u", org_id=None, email=None)
        _wire(monkeypatch, tmp_path, pool, {"ds-1": "1.0.0"})
        await sweep.run_sweeps(settings=_SETTINGS, kind="stt", only=None, max_minutes=0)
        unnamed = _query(pg_conn, swept)
        named = await sweep.run_sweeps(
            settings=_SETTINGS, kind="stt", only=frozenset({"acme/boxed-1"}), max_minutes=0
        )
    finally:
        await pool.close()

    assert unnamed == [(0,)]
    assert (named.models, named.opened) == (1, 1)
    assert _query(pg_conn, swept) == [(1,)]


async def test_a_model_version_bump_or_a_new_dataset_version_opens_a_new_sweep(
    pg_conn: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    pool = await _pool_with_model(pg_conn)
    try:
        versions = {"ds-1": "1.0.0"}
        _wire(monkeypatch, tmp_path, pool, versions)
        await _run(max_minutes=0)
        versions["ds-1"] = "1.1.0"
        redone = await _run(max_minutes=0)
        async with pool.connection() as conn:
            await conn.execute(
                "UPDATE benchmarks_v2.models SET version = 2 WHERE provider = 'acme'"
            )
        bumped = await _run(max_minutes=0)
    finally:
        await pool.close()

    assert (redone.opened, bumped.opened) == (1, 1)
    assert [row[:3] for row in _query(pg_conn, _SWEEPS)] == [
        (1, "ds-1", "1.0.0"),
        (1, "ds-1", "1.1.0"),
        (2, "ds-1", "1.1.0"),
    ]


async def test_a_sweep_runs_each_item_once_stores_it_and_completes(
    pg_conn: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    pool = await _pool_with_model(pg_conn)
    try:
        calls = _wire(monkeypatch, tmp_path, pool, {"ds-1": "1.0.0"})
        first = await _run()
        second = await _run()
    finally:
        await pool.close()

    assert (first.called, first.failed, first.completed) == (2, 0, 1)
    assert (second.called, second.completed) == (0, 0)
    assert len(calls) == 2
    assert _query(pg_conn, _SWEEPS) == [(1, "ds-1", "1.0.0", True)]
    assert _query(pg_conn, _RESULTS) == [("s1", "hello world"), ("s2", "hello world")]
    assert _query(pg_conn, _QUEUE) == []
    assert _query(pg_conn, "SELECT timings FROM benchmarks_v2.sweep_results LIMIT 1") == [
        (
            {
                "ttft_seconds": 0.2,
                "audio_to_final_seconds": 0.5,
                "ttfs_seconds": 0.25,
                "ttfa_ms": None,
            },
        )
    ]


async def test_an_item_the_provider_fails_is_run_again_on_the_next_run(
    pg_conn: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    pool = await _pool_with_model(pg_conn)
    try:
        _wire(
            monkeypatch,
            tmp_path,
            pool,
            {"ds-1": "1.0.0"},
            lambda n: RuntimeError("upstream 503") if n == 1 else "hello world",
        )
        first = await _run()
        queue_after_first = _query(pg_conn, _QUEUE)
        second = await _run()
    finally:
        await pool.close()

    assert (first.called, first.failed, first.completed) == (2, 1, 0)
    assert queue_after_first == [("s1", 2, "upstream 503")]
    assert (second.called, second.failed, second.scored, second.completed) == (1, 0, 1, 1)
    assert _query(pg_conn, _RESULTS) == [("s2", "hello world"), ("s1", "hello world")]
    assert _query(pg_conn, _QUEUE) == []


async def test_a_dead_key_stops_the_sweep_and_costs_no_tries(
    pg_conn: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    pool = await _pool_with_model(pg_conn)
    try:
        _wire(
            monkeypatch,
            tmp_path,
            pool,
            {"ds-1": "1.0.0"},
            lambda n: RuntimeError("HTTP 402 payment required") if n == 1 else "hello world",
        )
        summary = await _run()
    finally:
        await pool.close()

    assert (summary.called, summary.failed, summary.completed) == (1, 1, 0)
    assert _query(pg_conn, _QUEUE) == [("s1", 3, None), ("s2", 3, None)]


async def test_an_item_out_of_tries_stays_queued_at_zero_and_the_sweep_completes(
    pg_conn: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    pool = await _pool_with_model(pg_conn)
    try:
        calls = _wire(
            monkeypatch,
            tmp_path,
            pool,
            {"ds-1": "1.0.0"},
            lambda n: "hello world" if n == 2 else RuntimeError("upstream 503"),
        )
        runs = [await _run() for _ in range(4)]
    finally:
        await pool.close()

    assert [run.called for run in runs] == [2, 1, 1, 0]
    assert [run.completed for run in runs] == [0, 0, 1, 0]
    assert len(calls) == 4
    assert _query(pg_conn, _RESULTS) == [("s2", "hello world")]
    assert _query(pg_conn, _QUEUE) == [("s1", 0, "upstream 503")]


async def test_a_clean_transcript_is_scored_and_a_failed_call_is_not(
    pg_conn: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    pool = await _pool_with_model(pg_conn)
    try:
        _wire(
            monkeypatch,
            tmp_path,
            pool,
            {"ds-1": "1.0.0", "ds-2": "1.0.0"},
            lambda n: ("hello world", "hello", RuntimeError("upstream 503"), "hello world")[n - 1],
        )
        summary = await _run()
    finally:
        await pool.close()

    assert (summary.called, summary.failed, summary.scored) == (4, 1, 3)
    scores = _query(
        pg_conn,
        """SELECT w.dataset_id, r.sample_id, s.metric, s.metric_version, s.errors,
                  s.reference_units
           FROM benchmarks_v2.sweep_scores s
           JOIN benchmarks_v2.sweep_results r ON r.id = s.sweep_result_id
           JOIN benchmarks_v2.sweeps w ON w.id = r.sweep_id
           ORDER BY w.dataset_id, r.sample_id, s.metric""",
    )
    assert scores == [
        ("ds-1", "s1", "STT_TTS_CER", "5", 0, 11),
        ("ds-1", "s1", "WER", "5", 0, 2),
        ("ds-1", "s2", "STT_TTS_CER", "5", 6, 11),
        ("ds-1", "s2", "WER", "5", 1, 2),
        ("ds-2", "s2", "STT_TTS_CER", "5", 0, 11),
        ("ds-2", "s2", "WER", "5", 0, 2),
    ]


async def test_a_scheduled_run_scores_stored_transcripts_again_at_a_new_norm_version(
    pg_conn: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    scores = """SELECT r.sample_id, s.metric, s.metric_version, s.errors, s.reference_units
                FROM benchmarks_v2.sweep_scores s
                JOIN benchmarks_v2.sweep_results r ON r.id = s.sweep_result_id
                ORDER BY s.id"""
    pool = await _pool_with_model(pg_conn)
    try:
        calls = _wire(
            monkeypatch,
            tmp_path,
            pool,
            {"ds-1": "1.0.0"},
            lambda n: ("hello world", "hello")[n - 1],
        )
        await _run()
        for metric, scorer in list(sweep._SCORERS.items()):
            monkeypatch.setitem(sweep._SCORERS, metric, replace(scorer, version="6"))
        await _run()
        after_named = _query(pg_conn, scores)
        for _ in range(2):
            await sweep.run_sweeps(settings=_SETTINGS, kind="stt", max_minutes=1)
    finally:
        await pool.close()

    assert calls == [1, 2]
    assert after_named == [
        ("s1", "WER", "5", 0, 2),
        ("s1", "STT_TTS_CER", "5", 0, 11),
        ("s2", "WER", "5", 1, 2),
        ("s2", "STT_TTS_CER", "5", 6, 11),
    ]
    assert _query(pg_conn, scores) == [
        *after_named,
        ("s1", "WER", "6", 0, 2),
        ("s2", "WER", "6", 1, 2),
        ("s1", "STT_TTS_CER", "6", 0, 11),
        ("s2", "STT_TTS_CER", "6", 6, 11),
    ]


async def test_a_scheduled_run_scores_a_metric_the_stored_transcripts_never_had(
    pg_conn: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    pool = await _pool_with_model(pg_conn)
    try:
        calls = _wire(
            monkeypatch,
            tmp_path,
            pool,
            {"ds-1": "1.0.0"},
            lambda n: ("hello world", "hello")[n - 1],
        )
        await _run()
        pg_conn.execute("DELETE FROM benchmarks_v2.sweep_scores WHERE metric = 'STT_TTS_CER'")
        pg_conn.commit()
        await sweep.run_sweeps(settings=_SETTINGS, kind="stt", max_minutes=1)
    finally:
        await pool.close()

    assert calls == [1, 2]
    assert _query(
        pg_conn,
        """SELECT r.sample_id, s.metric, s.errors, s.reference_units
           FROM benchmarks_v2.sweep_scores s
           JOIN benchmarks_v2.sweep_results r ON r.id = s.sweep_result_id
           ORDER BY r.sample_id, s.metric""",
    ) == [
        ("s1", "STT_TTS_CER", 0, 11),
        ("s1", "WER", 0, 2),
        ("s2", "STT_TTS_CER", 6, 11),
        ("s2", "WER", 1, 2),
    ]


async def test_a_metric_is_scored_only_while_it_is_collected(
    pg_conn: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    scores = """SELECT r.sample_id, s.metric, s.errors, s.reference_units
                FROM benchmarks_v2.sweep_scores s
                JOIN benchmarks_v2.sweep_results r ON r.id = s.sweep_result_id
                ORDER BY r.sample_id, s.metric"""
    pool = await _pool_with_model(pg_conn)
    try:
        _wire(monkeypatch, tmp_path, pool, {"ds-1": "1.0.0"})
        pg_conn.execute("UPDATE benchmarks_v2.metrics SET collected = false")
        pg_conn.commit()
        await _run()
        while_off = _query(pg_conn, scores)
        pg_conn.execute("UPDATE benchmarks_v2.metrics SET collected = true WHERE code = 'WER'")
        pg_conn.commit()
        await sweep.run_sweeps(settings=_SETTINGS, kind="stt", max_minutes=1)
    finally:
        await pool.close()

    assert while_off == []
    assert _query(pg_conn, scores) == [("s1", "WER", 0, 2), ("s2", "WER", 0, 2)]


async def test_a_backfill_out_of_time_is_left_for_the_next_run(
    pg_conn: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    scores = """SELECT r.sample_id, s.errors, s.reference_units
                FROM benchmarks_v2.sweep_scores s
                JOIN benchmarks_v2.sweep_results r ON r.id = s.sweep_result_id
                WHERE s.metric = 'STT_TTS_CER'
                ORDER BY r.sample_id"""
    pool = await _pool_with_model(pg_conn)
    try:
        _wire(monkeypatch, tmp_path, pool, {"ds-1": "1.0.0"})
        monkeypatch.setattr(sweep, "_RESCORE_BATCH", 1)
        await _run()
        pg_conn.execute("DELETE FROM benchmarks_v2.sweep_scores WHERE metric = 'STT_TTS_CER'")
        pg_conn.commit()
        await sweep.run_sweeps(settings=_SETTINGS, kind="stt", max_minutes=0)
        out_of_time = _query(pg_conn, scores)
        await sweep.run_sweeps(settings=_SETTINGS, kind="stt", max_minutes=1)
    finally:
        await pool.close()

    assert out_of_time == []
    assert _query(pg_conn, scores) == [("s1", 0, 11), ("s2", 0, 11)]


async def test_judgejev_backfills_stored_transcripts_until_the_run_is_out_of_time(
    pg_conn: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    class Jev:
        def __init__(self, api_key: str) -> None: ...

        async def __aenter__(self) -> Jev:
            return self

        async def __aexit__(self, *_: object) -> None: ...

        async def system_one(self, **_: Any) -> Any:
            return SimpleNamespace(nouls={"c0": SimpleNamespace(noul=0.25)})

    scores = """SELECT r.sample_id, s.metric_version, s.errors, s.reference_units
                FROM benchmarks_v2.sweep_scores s
                JOIN benchmarks_v2.sweep_results r ON r.id = s.sweep_result_id
                WHERE s.metric = 'JudgeJev'
                ORDER BY r.sample_id"""
    keyed = cast(Settings, SimpleNamespace(typesafe_api_key=SecretStr("k")))
    pool = await _pool_with_model(pg_conn)
    try:
        _wire(
            monkeypatch,
            tmp_path,
            pool,
            {"ds-1": "1.0.0"},
            lambda n: ("hello world", "hello there")[n - 1],
        )
        monkeypatch.setattr(sweep, "AsyncTypeSafeClient", Jev)
        pg_conn.execute("UPDATE benchmarks_v2.metrics SET collected = false")
        pg_conn.commit()
        await _run()
        pg_conn.execute("UPDATE benchmarks_v2.metrics SET collected = true WHERE code = 'JudgeJev'")
        pg_conn.commit()
        await sweep.run_sweeps(settings=keyed, kind="stt", max_minutes=0)
        out_of_time = _query(pg_conn, scores)
        await sweep.run_sweeps(settings=keyed, kind="stt", max_minutes=1)
    finally:
        await pool.close()

    assert out_of_time == []
    assert _query(pg_conn, scores) == [
        ("s1", "5/jev-1.14.0/1", 0, 2),
        ("s2", "5/jev-1.14.0/1", 0.25, 2),
    ]


async def test_a_backfill_another_run_has_claimed_is_left_to_that_run(
    pg_conn: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    scores = "SELECT count(*) FROM benchmarks_v2.sweep_scores WHERE metric = 'STT_TTS_CER'"
    pool = await _pool_with_model(pg_conn)
    try:
        _wire(monkeypatch, tmp_path, pool, {"ds-1": "1.0.0"})
        await _run()
        pg_conn.execute("DELETE FROM benchmarks_v2.sweep_scores WHERE metric = 'STT_TTS_CER'")
        pg_conn.commit()
        async with model_claim(pool, "sweep_rescore:stt"):
            await sweep.run_sweeps(settings=_SETTINGS, kind="stt", max_minutes=1)
            while_claimed = _query(pg_conn, scores)
        await sweep.run_sweeps(settings=_SETTINGS, kind="stt", max_minutes=1)
    finally:
        await pool.close()

    assert while_claimed == [(0,)]
    assert _query(pg_conn, scores) == [(2,)]


async def test_a_score_that_is_already_stored_does_not_lose_the_rest_of_its_batch(
    pg_conn: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    pool = await _pool_with_model(pg_conn)
    try:
        _wire(monkeypatch, tmp_path, pool, {"ds-1": "1.0.0"})
        await _run()
        pg_conn.execute(
            """DELETE FROM benchmarks_v2.sweep_scores s USING benchmarks_v2.sweep_results r
               WHERE r.id = s.sweep_result_id AND s.metric = 'WER' AND r.sample_id = 's2'"""
        )
        pg_conn.commit()
        ids = dict(_query(pg_conn, "SELECT sample_id, id FROM benchmarks_v2.sweep_results"))
        late = Score(metric="WER", metric_version="5", errors=1, reference_units=2)
        await store_scores(pool, [(ids["s1"], late), (ids["s2"], late)])
    finally:
        await pool.close()

    assert _query(
        pg_conn,
        """SELECT r.sample_id, s.errors FROM benchmarks_v2.sweep_scores s
           JOIN benchmarks_v2.sweep_results r ON r.id = s.sweep_result_id
           WHERE s.metric = 'WER' ORDER BY r.sample_id""",
    ) == [("s1", 0), ("s2", 1)]


async def test_a_scheduled_run_leaves_an_older_model_versions_transcripts_unscored(
    pg_conn: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    pool = await _pool_with_model(pg_conn)
    try:
        _wire(monkeypatch, tmp_path, pool, {"ds-1": "1.0.0"})
        await _run()
        pg_conn.execute("DELETE FROM benchmarks_v2.sweep_scores WHERE metric = 'STT_TTS_CER'")
        pg_conn.execute("UPDATE benchmarks_v2.models SET version = 2 WHERE provider = 'acme'")
        pg_conn.commit()
        await sweep.run_sweeps(settings=_SETTINGS, kind="stt", max_minutes=1)
    finally:
        await pool.close()

    assert _query(
        pg_conn,
        """SELECT DISTINCT s.metric
           FROM benchmarks_v2.sweep_scores s
           JOIN benchmarks_v2.sweep_results r ON r.id = s.sweep_result_id
           JOIN benchmarks_v2.sweeps w ON w.id = r.sweep_id
           WHERE w.model_version = 1""",
    ) == [("WER",)]


async def test_a_metric_that_fails_to_score_leaves_the_items_other_scores(
    pg_conn: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    async def counts(reference: str, transcript: str) -> tuple[float, int]:
        raise ValueError("unscoreable")

    pool = await _pool_with_model(pg_conn)
    try:
        _wire(monkeypatch, tmp_path, pool, {"ds-1": "1.0.0"}, lambda n: "hello world")
        monkeypatch.setitem(sweep._SCORERS, Metric.STT_TTS_CER, sweep.Scorer("5", counts))
        summary = await _run()
    finally:
        await pool.close()

    assert summary.scored == 2
    assert _query(
        pg_conn,
        """SELECT r.sample_id, s.metric, s.errors, s.reference_units
           FROM benchmarks_v2.sweep_scores s
           JOIN benchmarks_v2.sweep_results r ON r.id = s.sweep_result_id
           ORDER BY r.sample_id""",
    ) == [("s1", "WER", 0, 2), ("s2", "WER", 0, 2)]


async def test_a_stored_transcript_that_fails_to_score_does_not_stop_the_rest(
    pg_conn: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    async def counts(reference: str, transcript: str) -> tuple[float, int]:
        if transcript == "hello":
            raise ValueError("unscoreable")
        return 0, 11

    pool = await _pool_with_model(pg_conn)
    try:
        _wire(
            monkeypatch,
            tmp_path,
            pool,
            {"ds-1": "1.0.0"},
            lambda n: ("hello world", "hello")[n - 1],
        )
        await _run()
        pg_conn.execute("DELETE FROM benchmarks_v2.sweep_scores WHERE metric = 'STT_TTS_CER'")
        pg_conn.commit()
        monkeypatch.setitem(sweep._SCORERS, Metric.STT_TTS_CER, sweep.Scorer("5", counts))
        await sweep.run_sweeps(settings=_SETTINGS, kind="stt", max_minutes=1)
    finally:
        await pool.close()

    assert _query(
        pg_conn,
        """SELECT r.sample_id, s.errors, s.reference_units
           FROM benchmarks_v2.sweep_scores s
           JOIN benchmarks_v2.sweep_results r ON r.id = s.sweep_result_id
           WHERE s.metric = 'STT_TTS_CER'""",
    ) == [("s1", 0, 11)]


async def test_a_run_out_of_time_leaves_the_rest_for_the_next_run(
    pg_conn: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    pool = await _pool_with_model(pg_conn)
    try:
        calls = _wire(monkeypatch, tmp_path, pool, {"ds-1": "1.0.0"})
        stopped = await _run(max_minutes=0)
        resumed = await _run()
    finally:
        await pool.close()

    assert (stopped.called, stopped.completed) == (0, 0)
    assert (resumed.called, resumed.completed) == (2, 1)
    assert len(calls) == 2


async def test_a_clip_that_fails_to_load_keeps_its_tries(
    pg_conn: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def broken(_dataset_id: str, settings: Any) -> Any:
        def fetch(_raw: Any) -> Any:
            raise OSError("storage unavailable")

        return fetch

    pool = await _pool_with_model(pg_conn)
    try:
        calls = _wire(monkeypatch, tmp_path, pool, {"ds-1": "1.0.0"})
        monkeypatch.setattr(sweep, "stt_item_fetcher", broken)
        summary = await _run()
    finally:
        await pool.close()

    assert (summary.called, summary.failed, summary.completed, len(calls)) == (0, 0, 0, 0)
    assert _query(pg_conn, _QUEUE) == [("s1", 3, None), ("s2", 3, None)]


async def test_an_item_whose_model_is_busy_keeps_its_tries(
    pg_conn: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    @asynccontextmanager
    async def busy(_pool: Any, _key: str, *, timeout_s: float) -> Any:
        yield False

    pool = await _pool_with_model(pg_conn)
    try:
        calls = _wire(monkeypatch, tmp_path, pool, {"ds-1": "1.0.0"})
        monkeypatch.setattr(sweep, "model_lock", busy)
        summary = await _run()
    finally:
        await pool.close()

    assert (summary.called, summary.completed, len(calls)) == (0, 0, 0)
    assert _query(pg_conn, _QUEUE) == [("s1", 3, None), ("s2", 3, None)]


def _stored(key: str, _path: Path) -> str:
    return f"gs://artifacts/{key}"


async def test_a_model_another_run_has_claimed_is_skipped_until_it_is_free(
    pg_conn: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    pool = await _pool_with_model(pg_conn)
    try:
        calls = _wire(monkeypatch, tmp_path, pool, {"ds-1": "1.0.0"})
        async with model_claim(pool, "model_lock:acme/fast-1") as claimed:
            skipped = await _run()
            calls_while_claimed = len(calls)
        freed = await _run()
    finally:
        await pool.close()

    assert claimed is True
    assert (skipped.opened, skipped.called, skipped.completed, calls_while_claimed) == (1, 0, 0, 0)
    assert (freed.called, freed.completed) == (2, 1)


def _points(reader: InMemoryMetricReader) -> dict[tuple[str, Any, Any], Any]:
    """{(metric name, provider, outcome): value} for everything reported so far."""
    data = reader.get_metrics_data()
    assert data is not None
    return {
        (metric.name, (p.attributes or {}).get("provider"), (p.attributes or {}).get("outcome")): (
            p.value
        )
        for rm in data.resource_metrics
        for sm in rm.scope_metrics
        for metric in sm.metrics
        for p in metric.data.data_points
        if isinstance(p, NumberDataPoint)
    }


def _metrics() -> InMemoryMetricReader:
    reader = InMemoryMetricReader()
    telemetry.configure_metrics(
        Settings(database_url="postgresql://u:p@localhost:5432/x"), readers=[reader]
    )
    return reader


async def test_the_queue_is_reported_for_every_model_even_when_a_limited_run_raises(
    pg_conn: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    async def boom(*_args: Any, **_kwargs: Any) -> bool:
        raise RuntimeError("boom")

    reader = _metrics()
    pool = await _pool_with_model(pg_conn)
    try:
        other = NewModel(modality=Benchmark.STT, provider="acme", model="fast-2")
        await RegistryStore(pool).insert_model(other, user_id="u", org_id=None, email=None)
        _wire(monkeypatch, tmp_path, pool, {"ds-1": "1.0.0"})
        both = frozenset({"acme/fast-1", "acme/fast-2"})
        await sweep.run_sweeps(settings=_SETTINGS, kind="stt", only=both, max_minutes=0)
        monkeypatch.setattr(sweep, "_work_sweep", boom)
        with pytest.raises(RuntimeError, match="boom"):
            await _run()
        points = _points(reader)
    finally:
        await pool.close()
        telemetry.shutdown_metrics()

    assert points == {(telemetry.SWEEP_QUEUED_GAUGE, None, None): 4}


async def test_a_failed_upload_is_ours_whatever_its_error_says(
    pg_conn: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    async def whisper(_path: Path, _settings: Any) -> str:
        return "good morning"

    def upload(_key: str, _path: Path) -> str:
        raise OSError("403 Forbidden: billing quota exceeded")

    reader = _metrics()
    pool, _ = await _tts(pg_conn, monkeypatch, tmp_path, whisper, upload)
    try:
        await _run(kind="tts")
        points = _points(reader)
    finally:
        await pool.close()
        telemetry.shutdown_metrics()

    assert points[(telemetry.SWEEP_ITEMS_COUNTER, "acme", "ours")] == 2


async def test_a_failed_whisper_call_is_counted_against_whisper(
    pg_conn: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    async def whisper(_path: Path, _settings: Any) -> str:
        raise RuntimeError("Error code: 429 - insufficient_quota")

    reader = _metrics()
    pool, _ = await _tts(pg_conn, monkeypatch, tmp_path, whisper)
    try:
        await _run(kind="tts")
        points = _points(reader)
    finally:
        await pool.close()
        telemetry.shutdown_metrics()

    assert points[(telemetry.SWEEP_ITEMS_COUNTER, "openai", "credit")] == 1


async def test_a_run_reports_each_items_outcome_and_what_it_left_queued(
    pg_conn: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    reader = _metrics()
    pool = await _pool_with_model(pg_conn)
    try:
        _wire(
            monkeypatch,
            tmp_path,
            pool,
            {"ds-1": "1.0.0"},
            lambda n: RuntimeError("rejected: HTTP 401") if n == 2 else "hello world",
        )
        await _run()
        points = _points(reader)
    finally:
        await pool.close()
        telemetry.shutdown_metrics()

    assert points == {
        (telemetry.SWEEP_ITEMS_COUNTER, "acme", "auth"): 1,
        (telemetry.SWEEP_ITEMS_COUNTER, "acme", "ok"): 1,
        (telemetry.SWEEP_QUEUED_GAUGE, None, None): 1,
    }


async def test_a_run_logs_what_it_found_its_progress_and_why_it_stopped(
    pg_conn: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    pool = await _pool_with_model(pg_conn)
    try:
        _wire(monkeypatch, tmp_path, pool, {"ds-1": "1.0.0"})
        monkeypatch.setattr(sweep, "_PROGRESS_EVERY_S", 0.0)
        with capture_logs() as cut_short:
            await _run(max_minutes=0)
        with capture_logs() as whole:
            await _run()
    finally:
        await pool.close()

    def line(logs: list[Any], event: str) -> dict[str, Any]:
        (found,) = [entry for entry in logs if entry["event"] == event]
        return {k: v for k, v in found.items() if k not in ("event", "log_level", "duration_s")}

    assert line(cut_short, "sweep_run_started") == {
        "kind": "stt",
        "models": 1,
        "opened": 1,
        "sweeps": 1,
        "queued": 2,
        "max_minutes": 0,
    }
    assert line(cut_short, "sweep_run_finished")["stopped"] == "out_of_time"
    assert line(whole, "sweep_run_finished") == {
        "kind": "stt",
        "models": 1,
        "opened": 0,
        "called": 2,
        "failed": 0,
        "scored": 2,
        "completed": 1,
        "queued": 0,
        "stopped": "finished",
    }
    assert [entry["left"] for entry in whole if entry["event"] == "sweep_progress"] == [2, 1]


async def _tts(
    conn: Any,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    whisper: Any,
    upload: Any = _stored,
) -> tuple[Any, list[tuple[str | None, str]]]:
    """A TTS model with two voices and a dataset of one prompt. Returns the pool and
    the (voice, text) pairs the provider was asked to speak."""
    apply_migrations(conn)
    pool = await open_pool(conn)
    voices = (Voice(id="f1", gender=Gender.FEMALE), Voice(id="m1", gender=Gender.MALE))
    new = NewModel(modality=Benchmark.TTS, provider="acme", model="fast-1", voices=voices)
    await RegistryStore(pool).insert_model(new, user_id="user_editor", org_id=None, email=None)
    prompts = [SimpleNamespace(testcase_id="t1", transcript="Good morning.", spoken_reference=None)]
    spoken: list[tuple[str | None, str]] = []

    class Provider:
        def __init__(self, *, settings: Any, model: str, voice: str | None) -> None:
            self.voice = voice

        async def synthesize(self, text: str) -> TTSResult:
            spoken.append((self.voice, text))
            path = tmp_path / f"{self.voice}.wav"
            path.write_bytes(b"audio")
            return TTSResult(
                provider="acme",
                model="fast-1",
                voice=self.voice or "",
                ttfa_ms=180.0,
                audio_path=path,
                error=None,
            )

    @asynccontextmanager
    async def fake_pool(_settings: Any) -> Any:
        yield pool

    async def nothing() -> None:
        return None

    monkeypatch.setattr(sweep, "lifespan_pool", fake_pool)
    monkeypatch.setattr(sweep, "SWEEP_TTS_DATASETS", ("tts-1",))
    monkeypatch.setattr(
        sweep, "dataset_manifest", lambda _id: SimpleNamespace(version="1.0.0", items=prompts)
    )
    monkeypatch.setattr(sweep, "_get_tts_providers", lambda: {"acme": Provider})
    monkeypatch.setattr(sweep, "_transcribe_with_whisper", whisper)
    monkeypatch.setattr(sweep, "_uploader", lambda _settings: upload)
    monkeypatch.setattr(sweep, "_close_http_clients", nothing)
    return pool, spoken


_TTS_QUEUE = "SELECT sample_id, voice, tries_left FROM benchmarks_v2.sweep_queue ORDER BY 1, 2"


async def test_a_tts_sweep_runs_each_prompt_in_each_voice_and_scores_the_whisper_transcript(
    pg_conn: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    async def whisper(_path: Path, _settings: Any) -> str:
        return "good morning"

    pool, spoken = await _tts(pg_conn, monkeypatch, tmp_path, whisper)
    try:
        queued = await _run(max_minutes=0, kind="tts")
        queue_before = _query(pg_conn, _TTS_QUEUE)
        summary = await _run(kind="tts")
    finally:
        await pool.close()

    assert (queued.opened, queued.called) == (1, 0)
    assert queue_before == [("t1", "f1", 3), ("t1", "m1", 3)]
    assert (summary.called, summary.failed, summary.scored, summary.completed) == (2, 0, 2, 1)
    assert sorted(spoken) == [("f1", "Good morning."), ("m1", "Good morning.")]
    assert not list(tmp_path.glob("*.wav"))
    assert _query(pg_conn, _TTS_QUEUE) == []
    assert _query(
        pg_conn,
        """SELECT r.voice, r.transcript, s.metric, s.errors, s.reference_units, r.audio_uri
           FROM benchmarks_v2.sweep_results r
           JOIN benchmarks_v2.sweep_scores s ON s.sweep_result_id = r.id ORDER BY 1, 3""",
    ) == [
        ("f1", "good morning", "STT_TTS_CER", 0, 12, "gs://artifacts/sweeps/1/t1/f1.wav"),
        ("f1", "good morning", "WER", 0, 2, "gs://artifacts/sweeps/1/t1/f1.wav"),
        ("m1", "good morning", "STT_TTS_CER", 0, 12, "gs://artifacts/sweeps/1/t1/m1.wav"),
        ("m1", "good morning", "WER", 0, 2, "gs://artifacts/sweeps/1/t1/m1.wav"),
    ]


async def test_a_tts_item_whisper_cannot_transcribe_loses_a_try(
    pg_conn: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    async def whisper(_path: Path, _settings: Any) -> str:
        raise RuntimeError("whisper unavailable")

    pool, spoken = await _tts(pg_conn, monkeypatch, tmp_path, whisper)
    try:
        summary = await _run(kind="tts")
    finally:
        await pool.close()

    assert (summary.called, summary.failed, summary.completed, len(spoken)) == (2, 2, 0, 2)
    assert not list(tmp_path.glob("*.wav"))
    assert _query(pg_conn, _QUEUE) == [
        ("t1", 2, "whisper: whisper unavailable"),
        ("t1", 2, "whisper: whisper unavailable"),
    ]
    assert _query(pg_conn, _RESULTS) == []


async def test_a_tts_item_whose_audio_cannot_be_kept_loses_a_try(
    pg_conn: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    async def whisper(_path: Path, _settings: Any) -> str:
        return "good morning"

    def upload(_key: str, _path: Path) -> str:
        raise OSError("bucket unavailable")

    pool, _ = await _tts(pg_conn, monkeypatch, tmp_path, whisper, upload)
    try:
        summary = await _run(kind="tts")
    finally:
        await pool.close()

    assert (summary.called, summary.failed, summary.completed) == (2, 2, 0)
    assert not list(tmp_path.glob("*.wav"))
    assert _query(pg_conn, _QUEUE) == [("t1", 2, "upload: bucket unavailable")] * 2
    assert _query(pg_conn, _RESULTS) == []
