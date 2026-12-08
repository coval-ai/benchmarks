# Copyright 2026 The Coval Benchmarks Authors
# SPDX-License-Identifier: Apache-2.0

"""GET /v3/{modality}/latency, its points and its probes over HTTP."""

from __future__ import annotations

from dataclasses import asdict
from datetime import UTC, datetime, timedelta
from typing import Any

import psycopg
from fastapi import FastAPI
from httpx import AsyncClient
from psycopg.types.json import Jsonb

from coval_bench.db.sweep_store import Timings
from coval_bench.registries import RegisteredModel
from coval_bench.registries.benchmarks import Benchmark
from tests.api.conftest import (
    COVAL_ORG,
    EA_MODEL,
    EA_ORG,
    EA_PROVIDER,
    _make_db_url,
    add_models,
    bearer,
    set_company_org,
)

NOW = datetime.now(UTC)


def _model_id(conn: Any, provider: str, model: str) -> int:
    row = conn.execute(
        "SELECT id FROM benchmarks_v2.models WHERE provider = %s AND model = %s", (provider, model)
    ).fetchone()
    return int(row[0])


def _probe(conn: Any, model_id: int, hours_ago: float, **fields: Any) -> None:
    at = NOW - timedelta(hours=hours_ago)
    error = fields.get("error")
    conn.execute(
        "INSERT INTO benchmarks_v2.probe_results"
        " (model_id, scheduled_at, sent_at, status, ttft_ms, ttfs_ms, ttfa_ms,"
        "  ttfa_leading_silence_ms, error, failure_origin, status_code)"
        " VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)",
        (
            model_id,
            at,
            at,
            "failed" if error else "succeeded",
            fields.get("ttft"),
            fields.get("ttfs"),
            fields.get("ttfa"),
            fields.get("silence"),
            error,
            fields.get("origin", "provider") if error else None,
            fields.get("status_code"),
        ),
    )


def _seed(postgresql: Any) -> tuple[int, int]:
    with psycopg.connect(_make_db_url(postgresql), autocommit=True) as conn:
        stt = _model_id(conn, "seed", "stt")
        tts = _model_id(conn, "seed", "tts-a")
        for hours_ago, ttft in enumerate((100.0, 200.0, 300.0), start=1):
            _probe(conn, stt, hours_ago, ttft=ttft, ttfs=ttft / 2)
        _probe(conn, stt, 4, error="no TTFS produced", ttft=250.0)
        _probe(conn, stt, 5, error="request failed", origin="runner", status_code=401)
        _probe(conn, stt, 6, error="clip did not load", origin="runner")
        _probe(conn, stt, 30, ttft=9000.0, ttfs=9000.0)
        _probe(conn, tts, 1, error="connection reset")
    return stt, tts


async def test_latency_is_percentiles_per_model_and_metric(
    client: AsyncClient, postgresql: Any
) -> None:
    stt, tts = _seed(postgresql)

    response = await client.get("/v3/stt/latency")

    assert response.status_code == 200
    rows = {(row["model_id"], row["metric"]): row for row in response.json()["latency"]}
    assert set(rows) == {(stt, "TTFT"), (stt, "TTFS")}
    assert rows[(stt, "TTFT")] == {
        "model_id": stt,
        "provider": "seed",
        "model": "stt",
        "metric": "TTFT",
        "unit": "milliseconds",
        "p25": 150.0,
        "p50": 200.0,
        "p75": 250.0,
        "p90": 280.0,
        "p95": 290.0,
        "mean": 200.0,
        "min": 100.0,
        "max": 300.0,
        "sample_count": 3,
        "failed_count": 1,
    }
    assert rows[(stt, "TTFS")]["p50"] == 100.0
    (down,) = (await client.get("/v3/tts/latency")).json()["latency"]
    assert (down["model_id"], down["metric"]) == (tts, "TTFA")
    assert (down["p50"], down["sample_count"], down["failed_count"]) == (None, 0, 1)


async def test_tts_latency_splits_ttfa_over_the_probes_that_measured_the_silence(
    client: AsyncClient, postgresql: Any
) -> None:
    with psycopg.connect(_make_db_url(postgresql), autocommit=True) as conn:
        tts = _model_id(conn, "seed", "tts-a")
        _probe(conn, tts, 1, ttfa=200.0, silence=50.0)
        _probe(conn, tts, 2, ttfa=300.0, silence=70.0)
        _probe(conn, tts, 3, ttfa=400.0)

    rows = {row["metric"]: row for row in (await client.get("/v3/tts/latency")).json()["latency"]}

    assert {metric: (row["p50"], row["sample_count"]) for metric, row in rows.items()} == {
        "TTFA": (300.0, 3),
        "TTFALeadingSilence": (60.0, 2),
        "TTFARoundtrip": (190.0, 2),
    }
    only = (await client.get("/v3/tts/latency?metric=TTFARoundtrip")).json()["latency"]
    assert [row["metric"] for row in only] == ["TTFARoundtrip"]


async def test_an_uncollected_model_with_only_failures_has_no_latency_rows(
    client: AsyncClient, postgresql: Any
) -> None:
    stt, tts = _seed(postgresql)
    with psycopg.connect(_make_db_url(postgresql), autocommit=True) as conn:
        conn.execute("UPDATE benchmarks_v2.models SET latency = false")

    measured = (await client.get("/v3/stt/latency")).json()["latency"]
    down = (await client.get("/v3/tts/latency")).json()["latency"]

    assert {(row["model_id"], row["failed_count"]) for row in measured} == {(stt, 1)}
    assert down == []


def _sweep(conn: Any, model_id: int, timings: list[Timings], completed: bool) -> None:
    sweep_id = conn.execute(
        "INSERT INTO benchmarks_v2.sweeps"
        " (model_id, model_version, dataset_id, dataset_version, completed_at)"
        " VALUES (%s, 1, %s, '1.0.0', CASE WHEN %s THEN now() END) RETURNING id",
        (model_id, f"ds-{completed}", completed),
    ).fetchone()[0]
    for n, timing in enumerate(timings):
        conn.execute(
            "INSERT INTO benchmarks_v2.sweep_results (sweep_id, sample_id, timings)"
            " VALUES (%s, %s, %s)",
            (sweep_id, f"s{n}", Jsonb(asdict(timing))),
        )


async def test_sweep_latency_is_cached_between_requests(
    client: AsyncClient, postgresql: Any
) -> None:
    with psycopg.connect(_make_db_url(postgresql), autocommit=True) as conn:
        stt = _model_id(conn, "seed", "stt")
        _sweep(conn, stt, [Timings(ttfs_seconds=0.1)], completed=True)
        first = (await client.get("/v3/stt/latency/sweep")).json()["latency"]
        conn.execute(
            "INSERT INTO benchmarks_v2.sweep_results (sweep_id, sample_id, timings)"
            " SELECT id, 'late', %s FROM benchmarks_v2.sweeps",
            (Jsonb(asdict(Timings(ttfs_seconds=0.9))),),
        )

    assert first[0]["sample_count"] == 1
    assert (await client.get("/v3/stt/latency/sweep")).json()["latency"] == first


async def test_sweep_latency_is_percentiles_over_a_models_completed_sweeps(
    client: AsyncClient, postgresql: Any
) -> None:
    with psycopg.connect(_make_db_url(postgresql), autocommit=True) as conn:
        stt = _model_id(conn, "seed", "stt")
        tts = _model_id(conn, "seed", "tts-a")
        _sweep(conn, stt, [Timings(ttfs_seconds=0.1), Timings(ttfs_seconds=0.3)], completed=True)
        _sweep(conn, stt, [Timings(ttfs_seconds=9.0)], completed=False)
        _sweep(conn, tts, [Timings(ttfa_ms=80.0)], completed=True)

    (swept,) = (await client.get("/v3/stt/latency/sweep")).json()["latency"]
    (spoken,) = (await client.get("/v3/tts/latency/sweep")).json()["latency"]
    probed = (await client.get("/v3/stt/latency")).json()["latency"]

    assert swept == {
        "model_id": stt,
        "provider": "seed",
        "model": "stt",
        "metric": "TTFS",
        "unit": "milliseconds",
        "p25": 150.0,
        "p50": 200.0,
        "p75": 250.0,
        "p90": 280.0,
        "p95": 290.0,
        "mean": 200.0,
        "min": 100.0,
        "max": 300.0,
        "sample_count": 2,
    }
    assert (spoken["model_id"], spoken["metric"], spoken["p50"]) == (tts, "TTFA", 80.0)
    assert probed == []


async def test_latency_filters_by_metric_and_window(client: AsyncClient, postgresql: Any) -> None:
    stt, _ = _seed(postgresql)

    async def rows(query: str) -> dict[tuple[int, str], Any]:
        body = (await client.get(f"/v3/stt/latency?{query}")).json()
        return {(row["model_id"], row["metric"]): row for row in body["latency"]}

    assert set(await rows("metric=TTFS")) == {(stt, "TTFS")}
    week = (await rows("window=7d"))[(stt, "TTFT")]
    assert (week["sample_count"], week["max"]) == (4, 9000.0)


async def test_an_unpublished_model_is_only_in_its_own_orgs_latency(
    client: AsyncClient, postgresql: Any
) -> None:
    add_models(
        postgresql,
        RegisteredModel(
            benchmark=Benchmark.STT,
            provider=EA_PROVIDER,
            model=EA_MODEL,
            latency=True,
            quality=True,
            visibility="partner",
        ),
    )
    set_company_org(postgresql, EA_PROVIDER, "org_test_linked")
    with psycopg.connect(_make_db_url(postgresql), autocommit=True) as conn:
        hidden = _model_id(conn, EA_PROVIDER, EA_MODEL)
        _probe(conn, hidden, 1, ttft=150.0, ttfs=80.0)

    public = await client.get("/v3/stt/latency")
    partner = await client.get("/v3/stt/latency", headers=bearer(sub="u", org_id="org_test_linked"))

    assert hidden not in {row["model_id"] for row in public.json()["latency"]}
    assert hidden in {row["model_id"] for row in partner.json()["latency"]}
    assert partner.headers["Cache-Control"] == "private, no-store"


async def test_a_bad_parameter_is_named_in_the_error(client: AsyncClient) -> None:
    response = await client.get("/v3/stt/latency?window=2h")

    assert response.status_code == 400
    error = response.json()["error"]
    assert (error["code"], error["param"]) == ("invalid_parameter", "window")
    assert "24h" in error["message"]


async def test_a_metric_of_another_modality_has_no_points(
    client: AsyncClient, postgresql: Any
) -> None:
    _seed(postgresql)

    for path in ("/v3/tts/latency/points?metric=TTFT", "/v3/stt/latency/points?metric=TTFA"):
        body = (await client.get(path)).json()
        assert (body["points"], body["bucket_seconds"]) == ([], 1800)


def test_the_schema_lists_the_modalities_and_the_not_found(app: FastAPI) -> None:
    for path in ("/v3/{modality}/quality", "/v3/{modality}/latency", "/v3/{modality}/sweeps"):
        get = app.openapi()["paths"][path]["get"]
        (modality,) = [p for p in get["parameters"] if p["name"] == "modality"]
        assert modality["schema"]["enum"] == ["llm", "s2s", "stt", "tts"]
        assert "404" in get["responses"]


async def test_an_unknown_v3_path_is_a_not_found_error(client: AsyncClient) -> None:
    for path in ("/v3/nope", "/v3/video/latency", "/v3/STT/latency"):
        response = await client.get(path)

        assert response.status_code == 404
        assert response.json()["error"]["code"] == "not_found"


async def test_points_are_one_per_tick_with_a_null_for_a_provider_failure(
    client: AsyncClient, postgresql: Any
) -> None:
    stt, _ = _seed(postgresql)

    response = await client.get("/v3/stt/latency/points?metric=TTFT")

    assert response.status_code == 200
    body = response.json()
    assert (body["metric"], body["unit"], body["bucket_seconds"]) == ("TTFT", "milliseconds", 1800)
    assert {point["model_id"] for point in body["points"]} == {stt}
    assert {(point["provider"], point["model"]) for point in body["points"]} == {("seed", "stt")}
    assert [point["value"] for point in body["points"]] == [None, 300.0, 200.0, 100.0]
    times = [point["scheduled_at"] for point in body["points"]]
    assert times == sorted(times)


async def test_longer_windows_average_points_into_buckets(
    client: AsyncClient, postgresql: Any
) -> None:
    with psycopg.connect(_make_db_url(postgresql), autocommit=True) as conn:
        tts = _model_id(conn, "seed", "tts-a")
        day = NOW.replace(hour=12, minute=0, second=0, microsecond=0) - timedelta(days=3)
        for minute, ttfa in ((0, 100.0), (30, 300.0)):
            _probe(conn, tts, (NOW - day).total_seconds() / 3600 - minute / 60, ttfa=ttfa)

    week = (await client.get("/v3/tts/latency/points?metric=TTFA&window=7d")).json()
    month = (await client.get("/v3/tts/latency/points?metric=TTFA&window=30d")).json()

    assert week["bucket_seconds"] == 3600
    assert [point["value"] for point in week["points"]] == [200.0]
    assert week["points"][0]["scheduled_at"].startswith(day.strftime("%Y-%m-%dT12:00:00"))
    assert month["bucket_seconds"] == 86400
    assert [point["value"] for point in month["points"]] == [200.0]
    assert month["points"][0]["scheduled_at"].startswith(day.strftime("%Y-%m-%dT00:00:00"))


async def test_points_take_a_percentile_or_the_maximum_of_each_bucket(
    client: AsyncClient, postgresql: Any
) -> None:
    with psycopg.connect(_make_db_url(postgresql), autocommit=True) as conn:
        tts = _model_id(conn, "seed", "tts-a")
        day = NOW.replace(hour=12, minute=0, second=0, microsecond=0) - timedelta(days=3)
        for minute, ttfa in ((0, 100.0), (30, 300.0)):
            _probe(conn, tts, (NOW - day).total_seconds() / 3600 - minute / 60, ttfa=ttfa)

    async def week(statistic: str) -> tuple[str, list[float]]:
        path = f"/v3/tts/latency/points?metric=TTFA&window=7d&statistic={statistic}"
        body = (await client.get(path)).json()
        return body["statistic"], [point["value"] for point in body["points"]]

    assert await week("p25") == ("p25", [150.0])
    assert await week("p75") == ("p75", [250.0])
    assert await week("p90") == ("p90", [280.0])
    assert await week("p100") == ("p100", [300.0])
    assert (await client.get("/v3/tts/latency/points?metric=TTFA&statistic=p99")).status_code == 400


async def test_points_need_a_metric_and_hide_unpublished_models(
    client: AsyncClient, postgresql: Any
) -> None:
    add_models(
        postgresql,
        RegisteredModel(
            benchmark=Benchmark.STT,
            provider=EA_PROVIDER,
            model=EA_MODEL,
            latency=True,
            quality=True,
            visibility="partner",
        ),
    )
    set_company_org(postgresql, EA_PROVIDER, "org_test_linked")
    with psycopg.connect(_make_db_url(postgresql), autocommit=True) as conn:
        _probe(conn, _model_id(conn, EA_PROVIDER, EA_MODEL), 1, ttft=150.0)

    missing = await client.get("/v3/stt/latency/points")
    public = await client.get("/v3/stt/latency/points?metric=TTFT")
    partner = await client.get(
        "/v3/stt/latency/points?metric=TTFT", headers=bearer(sub="u", org_id="org_test_linked")
    )

    assert missing.status_code == 400
    assert missing.json()["error"]["param"] == "metric"
    assert public.json()["points"] == []
    assert [point["value"] for point in partner.json()["points"]] == [150.0]


async def test_a_coval_only_metric_is_left_out_for_the_public(
    client: AsyncClient, postgresql: Any
) -> None:
    stt, _ = _seed(postgresql)
    with psycopg.connect(_make_db_url(postgresql), autocommit=True) as conn:
        conn.execute("UPDATE benchmarks_v2.metrics SET visibility = 'coval' WHERE code = 'TTFS'")
    staff = bearer(org_id=COVAL_ORG)

    public = {
        (row["model_id"], row["metric"])
        for row in (await client.get("/v3/stt/latency")).json()["latency"]
    }
    internal = (await client.get("/v3/stt/latency", headers=staff)).json()["latency"]

    assert (stt, "TTFT") in public
    assert (stt, "TTFS") not in public
    assert (stt, "TTFS") in {(row["model_id"], row["metric"]) for row in internal}
    assert (await client.get("/v3/stt/latency/points?metric=TTFS")).json()["points"] == []
    assert (await client.get("/v3/stt/latency/points?metric=TTFS", headers=staff)).json()["points"]


async def test_coval_sees_every_probe_of_a_model_and_no_one_else_does(
    client: AsyncClient, postgresql: Any
) -> None:
    stt, _ = _seed(postgresql)
    staff = bearer(sub="u", org_id=COVAL_ORG)
    url = f"/v3/stt/latency/probes?model_id={stt}"

    day = (await client.get(url, headers=staff)).json()["probes"]
    week = (await client.get(f"{url}&window=7d", headers=staff)).json()["probes"]
    anonymous = await client.get(url)
    partner = await client.get(url, headers=bearer(sub="u", org_id=EA_ORG))
    other_modality = await client.get(f"/v3/tts/latency/probes?model_id={stt}", headers=staff)

    assert [probe["ttft_ms"] for probe in day] == [None, None, 250.0, 300.0, 200.0, 100.0]
    assert len(week) == 7
    assert day[1].pop("scheduled_at") == day[1].pop("sent_at")
    assert day[1] == {
        "voice": None,
        "status": "failed",
        "ttft_ms": None,
        "ttfs_ms": None,
        "ttfa_ms": None,
        "error": "request failed",
        "failure_origin": "runner",
        "status_code": 401,
    }
    assert anonymous.status_code == 403
    assert partner.status_code == 403
    assert other_modality.status_code == 404
