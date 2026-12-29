# Copyright 2026 The Coval Benchmarks Authors
# SPDX-License-Identifier: Apache-2.0

"""GET /v3/s2s/scores and its points over HTTP."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

import psycopg
import pytest
from httpx import AsyncClient

from coval_bench.registries import RegisteredModel
from coval_bench.registries.benchmarks import Benchmark
from tests.api.conftest import COVAL_ORG, _make_db_url, add_models, bearer

URL = "/v3/s2s/scores"
NOW = datetime.now(UTC)


@pytest.fixture(autouse=True)
def registry(postgresql: Any) -> None:
    add_models(
        postgresql,
        *(
            RegisteredModel(
                benchmark=Benchmark.S2S,
                provider="seed",
                model=model,
                latency=False,
                quality=False,
                visibility=visibility,
            )
            for model, visibility in (("voice", "public"), ("voice-next", "coval"))
        ),
    )
    with psycopg.connect(_make_db_url(postgresql), autocommit=True) as conn:
        conn.execute(
            "INSERT INTO benchmarks_v2.benchmarks"
            " (slug, modality, name, visibility, updated_by_user_id)"
            " VALUES ('workflow-bank', 'S2S', 'Workflow bank', 'public', 'tests')"
        )


def _model_id(postgresql: Any, model: str) -> int:
    with psycopg.connect(_make_db_url(postgresql)) as conn:
        row = conn.execute(
            "SELECT id FROM benchmarks_v2.models WHERE provider = 'seed' AND model = %s", (model,)
        ).fetchone()
    assert row is not None
    return int(row[0])


def _call(
    postgresql: Any,
    simulation_id: str,
    scores: dict[str, float],
    *,
    model: str = "voice",
    test_set: str = "workflow-bank.v1",
    persona: str = "clean",
    days_ago: int = 1,
) -> None:
    """One call's scores, one row per metric."""
    with psycopg.connect(_make_db_url(postgresql), autocommit=True) as conn:
        for metric, value in scores.items():
            conn.execute(
                "INSERT INTO benchmarks_v2.s2s_results (simulation_id, metric, value, model_id,"
                " test_set, test_case, persona, started_at)"
                " VALUES (%s, %s, %s, %s, %s, 'case-1', %s, %s)",
                (
                    simulation_id,
                    metric,
                    value,
                    _model_id(postgresql, model),
                    test_set,
                    persona,
                    NOW - timedelta(days=days_ago),
                ),
            )


async def test_scores_are_stats_over_the_windows_calls(
    client: AsyncClient, postgresql: Any
) -> None:
    for index, v2v in enumerate((100.0, 200.0, 300.0)):
        _call(postgresql, f"clean-{index}", {"V2V": v2v})
    _call(postgresql, "hard-0", {"V2V": 400.0}, persona="hard")
    _call(postgresql, "old", {"V2V": 9000.0}, days_ago=10)
    _call(postgresql, "still-fetching", {"V2V": 9000.0})
    with psycopg.connect(_make_db_url(postgresql), autocommit=True) as conn:
        conn.execute(
            "INSERT INTO benchmarks_v2.s2s_fetch_queue (simulation_id, model_id,"
            " test_set, test_case, persona, started_at)"
            " VALUES ('still-fetching', %s, 'workflow-bank.v1', 'case-1', 'clean', now())",
            (_model_id(postgresql, "voice"),),
        )
    row = {
        "model_id": _model_id(postgresql, "voice"),
        "provider": "seed",
        "model": "voice",
        "benchmark": "workflow-bank",
        "benchmark_version": "v1",
        "metric": "V2V",
        "unit": "milliseconds",
    }
    clean = {
        **row,
        "condition": "clean",
        "mean": 200.0,
        "stddev": 100.0,
        "min": 100.0,
        "p25": 150.0,
        "p50": 200.0,
        "p75": 250.0,
        "p90": 280.0,
        "p95": 290.0,
        "max": 300.0,
        "sample_count": 3,
    }
    hard = {
        **row,
        "condition": "hard",
        "stddev": None,
        "sample_count": 1,
        **dict.fromkeys(("mean", "min", "p25", "p50", "p75", "p90", "p95", "max"), 400.0),
    }
    pooled = {
        **row,
        "condition": None,
        "mean": 250.0,
        "stddev": 129.1,
        "min": 100.0,
        "p25": 175.0,
        "p50": 250.0,
        "p75": 325.0,
        "p90": 370.0,
        "p95": 385.0,
        "max": 400.0,
        "sample_count": 4,
    }

    together = await client.get(URL)
    by_condition = await client.get(URL, params={"breakdown": "condition"})
    month = await client.get(URL, params={"window": "30d", "metric": "V2V"})

    assert together.json() == {"scores": [pooled]}
    assert by_condition.json() == {"scores": [clean, hard]}
    assert [(row["max"], row["sample_count"]) for row in month.json()["scores"]] == [(9000.0, 5)]


async def test_a_judge_of_the_interruption_counts_only_calls_where_the_cue_landed(
    client: AsyncClient, postgresql: Any
) -> None:
    calls = {
        "landed": {"InterruptionCueLanded": 1.0, "InterruptionYielded": 100.0},
        "missed": {"InterruptionCueLanded": 0.0, "InterruptionYielded": 0.0},
        "no-cue-score": {"InterruptionYielded": 0.0},
    }
    for simulation_id, scores in calls.items():
        _call(postgresql, simulation_id, scores, test_set="interruption-yield.v1")

    answer = await client.get(URL, headers=bearer(org_id=COVAL_ORG))

    assert [
        (row["metric"], row["mean"], row["sample_count"]) for row in answer.json()["scores"]
    ] == [("InterruptionCueLanded", 0.5, 2), ("InterruptionYielded", 100.0, 1)]


async def test_only_coval_sees_an_unlisted_test_set_or_a_coval_model(
    client: AsyncClient, postgresql: Any
) -> None:
    _call(postgresql, "public", {"V2V": 100.0})
    _call(postgresql, "unlisted", {"V2V": 100.0}, test_set="id-roulette.v2.1")
    _call(postgresql, "coval-model", {"V2V": 100.0}, model="voice-next")
    voice, voice_next = _model_id(postgresql, "voice"), _model_id(postgresql, "voice-next")

    anonymous = await client.get(URL)
    staff = await client.get(URL, headers=bearer(org_id=COVAL_ORG))
    one_model = await client.get(
        URL,
        params={"model_id": voice, "benchmark": "id-roulette"},
        headers=bearer(org_id=COVAL_ORG),
    )

    def listed(answer: Any) -> list[tuple[int, str, str]]:
        return [
            (row["model_id"], row["benchmark"], row["benchmark_version"])
            for row in answer.json()["scores"]
        ]

    assert listed(anonymous) == [(voice, "workflow-bank", "v1")]
    assert listed(staff) == [
        (voice, "id-roulette", "v2.1"),
        (voice, "workflow-bank", "v1"),
        (voice_next, "workflow-bank", "v1"),
    ]
    assert listed(one_model) == [(voice, "id-roulette", "v2.1")]


async def test_points_are_one_per_model_and_day(client: AsyncClient, postgresql: Any) -> None:
    for index, v2v in enumerate((100.0, 200.0, 600.0)):
        _call(postgresql, f"yesterday-{index}", {"V2V": v2v}, persona=("clean", "hard")[index % 2])
    _call(postgresql, "earlier", {"V2V": 400.0}, days_ago=3)
    _call(postgresql, "old", {"V2V": 9000.0}, days_ago=10)
    _call(postgresql, "other-set", {"V2V": 9000.0}, test_set="id-roulette.v2")
    _call(postgresql, "other-metric", {"CallLength": 9000.0})
    params = {"benchmark": "workflow-bank", "metric": "V2V"}

    mean = (await client.get(f"{URL}/points", params=params)).json()
    worst = (await client.get(f"{URL}/points", params={**params, "statistic": "max"})).json()

    def day(days_ago: int) -> str:
        return (NOW - timedelta(days=days_ago)).date().isoformat()

    point = {
        "model_id": _model_id(postgresql, "voice"),
        "provider": "seed",
        "model": "voice",
        "benchmark_version": "v1",
    }
    assert mean == {
        "benchmark": "workflow-bank",
        "metric": "V2V",
        "statistic": "mean",
        "unit": "milliseconds",
        "points": [
            {**point, "day": day(3), "value": 400.0, "sample_count": 1},
            {**point, "day": day(1), "value": 300.0, "sample_count": 3},
        ],
    }
    assert [(row["value"], row["sample_count"]) for row in worst["points"]] == [
        (400.0, 1),
        (600.0, 3),
    ]


async def test_a_metric_that_is_a_word_has_no_scores(client: AsyncClient, postgresql: Any) -> None:
    _call(postgresql, "sim-1", {"V2V": 100.0})
    with psycopg.connect(_make_db_url(postgresql), autocommit=True) as conn:
        conn.execute(
            "INSERT INTO benchmarks_v2.s2s_results (simulation_id, metric, text_value, model_id,"
            " test_set, test_case, persona, started_at)"
            " SELECT simulation_id, 'EndReason', 'SCRIPT_DIVERGED', model_id, test_set,"
            " test_case, persona, started_at FROM benchmarks_v2.s2s_results"
        )

    answer = await client.get(URL, headers=bearer(org_id=COVAL_ORG))

    assert {row["metric"] for row in answer.json()["scores"]} == {"V2V"}


async def test_points_follow_the_same_rules_as_scores(client: AsyncClient, postgresql: Any) -> None:
    _call(postgresql, "unlisted", {"V2V": 100.0}, test_set="id-roulette.v2")
    calls = {
        "landed": {"InterruptionCueLanded": 1.0, "InterruptionYielded": 100.0},
        "missed": {"InterruptionCueLanded": 0.0, "InterruptionYielded": 0.0},
    }
    for simulation_id, scores in calls.items():
        _call(postgresql, simulation_id, scores, test_set="interruption-yield.v1")
    unlisted = {"benchmark": "id-roulette", "metric": "V2V"}
    yielded = {"benchmark": "interruption-yield", "metric": "InterruptionYielded"}
    as_staff = bearer(org_id=COVAL_ORG)

    anonymous = await client.get(f"{URL}/points", params=unlisted)
    staff = await client.get(f"{URL}/points", params=unlisted, headers=as_staff)
    judged = await client.get(f"{URL}/points", params=yielded, headers=as_staff)

    def values(answer: Any) -> list[tuple[float, int]]:
        return [(row["value"], row["sample_count"]) for row in answer.json()["points"]]

    assert [values(answer) for answer in (anonymous, staff, judged)] == [
        [],
        [(100.0, 1)],
        [(100.0, 1)],
    ]


async def test_a_renamed_model_keeps_its_scores(client: AsyncClient, postgresql: Any) -> None:
    _call(postgresql, "clean-0", {"V2V": 100.0})
    with psycopg.connect(_make_db_url(postgresql), autocommit=True) as conn:
        conn.execute(
            "UPDATE benchmarks_v2.models SET model = 'voice-renamed'"
            " WHERE provider = 'seed' AND model = 'voice'"
        )

    answer = await client.get(URL)

    assert [(row["model"], row["sample_count"]) for row in answer.json()["scores"]] == [
        ("voice-renamed", 1)
    ]
