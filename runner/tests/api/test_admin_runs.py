# Copyright 2026 The Coval Benchmarks Authors
# SPDX-License-Identifier: Apache-2.0

"""Starting one S2S run from the admin API."""

from __future__ import annotations

import time
from typing import Any

import pytest
from fastapi import FastAPI
from httpx import AsyncClient

from coval_bench.api.routers import admin_runs
from coval_bench.s2s.corral_start import CorralStartError
from tests.api.conftest import COVAL_ORG, EA_ORG, bearer

_JOB = "projects/p/locations/r/jobs/harness"
_MAP = {
    "desk": {
        "v1": {
            "agents": {
                "acme/talk-2": {"id": "a1", "provider": "acme", "registry_model": "talk"},
                "acme/base-1": {"id": "a2", "provider": "acme", "registry_model": "base-1"},
            },
            "personas": {"quiet": {"id": "p1"}, "noisy": {"id": "p2"}},
            "metric_ids": {"judge": "m1", "latency": "m2"},
            "test_case_ids": {"refund": "t1", "upgrade": "t2"},
            "prompt_from": "acme/base-1",
        },
        "v2": {
            "personas": {"quiet": {"id": "p1"}},
            "metric_ids": {"latency": "m2"},
            "system_prompt_uri": "gs://b/prompt.txt",
            "tools_uri": "gs://b/tools.json",
        },
    }
}


def _admin_headers() -> dict[str, str]:
    return bearer(sub="user_admin", org_id=COVAL_ORG, email="admin@coval.dev")


@pytest.fixture
def started(app: FastAPI, monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, list[str]]]:
    starts: list[tuple[str, list[str]]] = []
    app.state.settings = app.state.settings.model_copy(
        update={"corral_job": _JOB, "s2s_scenario_map_uri": "gs://maps/map.json"}
    )

    def _start(job: str, args: list[str]) -> str:
        starts.append((job, list(args)))
        return "harness-abc12"

    monkeypatch.setattr(admin_runs, "start_corral", _start)
    monkeypatch.setattr(admin_runs, "read_scenario_map", lambda uri: _MAP)
    return starts


async def _model(
    client: AsyncClient, model: str = "talk", modality: str = "S2S", **fields: Any
) -> int:
    body: dict[str, Any] = {"modality": modality, "provider": "acme", "model": model}
    if modality == "S2S":
        body["architecture"] = "speech-to-speech"
    body.update(fields)
    response = await client.post("/v1/admin/models", json=body, headers=_admin_headers())
    assert response.status_code == 201, response.text
    created: int = response.json()["id"]
    return created


async def _start_run(client: AsyncClient, **body: Any) -> Any:
    return await client.post("/v1/admin/runs", json=body, headers=_admin_headers())


async def test_only_coval_admins_can_start_a_run(
    client: AsyncClient, started: list[tuple[str, list[str]]]
) -> None:
    body = {"model_id": 1, "test_set": "desk.v1"}
    assert (await client.post("/v1/admin/runs", json=body)).status_code == 401
    partner = bearer(sub="user_partner", org_id=EA_ORG)
    assert (await client.post("/v1/admin/runs", json=body, headers=partner)).status_code == 403
    assert started == []


async def test_a_run_starts_on_everything_the_test_set_lists(
    client: AsyncClient, started: list[tuple[str, list[str]]]
) -> None:
    response = await _start_run(client, model_id=await _model(client), test_set="desk.v1")
    assert response.status_code == 202
    assert response.headers["Cache-Control"] == "private, no-store"
    assert response.json() == {
        "execution": "harness-abc12",
        "model": "acme/talk-2",
        "test_set": "desk.v1",
        "personas": ["quiet", "noisy"],
        "metrics": ["judge", "latency"],
        "test_cases": None,
        "started_by": "admin@coval.dev",
    }
    assert started == [
        (_JOB, ["benchmark", "--assets", "desk.v1", "--s2s", "acme/talk-2", "--personas", "all"])
    ]


async def test_a_run_can_name_personas_metrics_and_test_cases(
    client: AsyncClient, started: list[tuple[str, list[str]]]
) -> None:
    response = await _start_run(
        client,
        model_id=await _model(client),
        test_set="desk.v1",
        personas=["noisy"],
        metrics=["judge"],
        test_cases=["refund"],
    )
    assert response.status_code == 202
    assert response.json()["personas"] == ["noisy"]
    assert response.json()["test_cases"] == ["refund"]
    assert started[0][1][-6:] == [
        "--personas",
        "noisy",
        "--metrics",
        "judge",
        "--test-cases",
        "refund",
    ]


async def test_a_model_without_an_agent_borrows_the_test_sets_prompt(
    client: AsyncClient, started: list[tuple[str, list[str]]]
) -> None:
    response = await _start_run(client, model_id=await _model(client, "new-1"), test_set="desk.v1")
    assert response.status_code == 202
    assert response.json()["model"] == "acme/new-1"
    assert started[0][1][3:7] == ["--s2s", "acme/new-1", "--prompt-from", "acme/base-1"]


async def test_a_test_set_with_its_own_prompt_file_borrows_none(
    client: AsyncClient, started: list[tuple[str, list[str]]]
) -> None:
    response = await _start_run(client, model_id=await _model(client, "new-1"), test_set="desk.v2")
    assert response.status_code == 202
    assert "--prompt-from" not in started[0][1]


@pytest.mark.parametrize("prompt_from", [None, "acme/gone"])
async def test_no_prompt_to_borrow_is_refused(
    client: AsyncClient,
    started: list[tuple[str, list[str]]],
    monkeypatch: pytest.MonkeyPatch,
    prompt_from: str | None,
) -> None:
    test_set = {**_MAP["desk"]["v1"], "prompt_from": prompt_from}
    monkeypatch.setattr(admin_runs, "read_scenario_map", lambda uri: {"desk": {"v1": test_set}})
    response = await _start_run(client, model_id=await _model(client, "new-1"), test_set="desk.v1")
    assert response.status_code == 422
    assert response.json()["detail"] == "desk.v1 has no prompt for acme/new-1"
    assert started == []


async def test_a_model_named_like_another_models_agent_is_refused(
    client: AsyncClient, started: list[tuple[str, list[str]]]
) -> None:
    response = await _start_run(client, model_id=await _model(client, "talk-2"), test_set="desk.v1")
    assert response.status_code == 422
    assert response.json()["detail"] == "acme/talk-2 is another model's agent on desk.v1"
    assert started == []


@pytest.mark.parametrize(
    "fields",
    [
        {"architecture": "cascaded"},
        {"architecture": "speech-to-speech", "orchestration": "platform"},
    ],
)
async def test_only_a_speech_to_speech_model_on_the_harness_starts(
    client: AsyncClient, started: list[tuple[str, list[str]]], fields: dict[str, str]
) -> None:
    response = await _start_run(client, model_id=await _model(client, **fields), test_set="desk.v1")
    assert response.status_code == 422
    assert started == []


@pytest.mark.parametrize("field", ["personas", "metrics", "test_cases"])
async def test_a_name_given_twice_is_refused(
    client: AsyncClient, started: list[tuple[str, list[str]]], field: str
) -> None:
    names = {"personas": "quiet", "metrics": "judge", "test_cases": "refund"}
    body = {"model_id": await _model(client), "test_set": "desk.v1", field: [names[field]] * 2}
    response = await _start_run(client, **body)
    assert response.status_code == 422
    assert started == []


@pytest.mark.parametrize(
    ("field", "detail"),
    [
        ("personas", "desk.v1 has no persona loud; it has quiet, noisy"),
        ("metrics", "desk.v1 has no metric loud; it has judge, latency"),
        ("test_cases", "desk.v1 has no test case loud; it has refund, upgrade"),
    ],
)
async def test_a_name_the_test_set_lacks_is_refused(
    client: AsyncClient, started: list[tuple[str, list[str]]], field: str, detail: str
) -> None:
    body = {"model_id": await _model(client), "test_set": "desk.v1", field: ["loud"]}
    response = await _start_run(client, **body)
    assert response.status_code == 422
    assert response.json()["detail"] == detail
    assert started == []


async def test_metrics_cannot_leave_out_the_judge(
    client: AsyncClient, started: list[tuple[str, list[str]]]
) -> None:
    response = await _start_run(
        client, model_id=await _model(client), test_set="desk.v1", metrics=["latency"]
    )
    assert response.status_code == 422
    assert started == []


async def test_an_empty_list_is_refused(
    client: AsyncClient, started: list[tuple[str, list[str]]]
) -> None:
    response = await _start_run(
        client, model_id=await _model(client), test_set="desk.v1", personas=[]
    )
    assert response.status_code == 422
    assert started == []


async def test_an_unknown_model_or_test_set_is_not_found(
    client: AsyncClient, started: list[tuple[str, list[str]]]
) -> None:
    assert (await _start_run(client, model_id=999_999, test_set="desk.v1")).status_code == 404
    model_id = await _model(client)
    assert (await _start_run(client, model_id=model_id, test_set="desk.v9")).status_code == 404
    assert started == []


async def test_a_model_of_another_modality_is_not_found(
    client: AsyncClient, started: list[tuple[str, list[str]]], monkeypatch: pytest.MonkeyPatch
) -> None:
    from coval_bench.api.routers import admin_models

    monkeypatch.setattr(admin_models, "_implemented_providers", lambda modality: None)
    model_id = await _model(client, "stt-1", modality="STT")
    assert (await _start_run(client, model_id=model_id, test_set="desk.v1")).status_code == 404
    assert started == []


@pytest.mark.parametrize("unset", ["corral_job", "s2s_scenario_map_uri"])
async def test_starting_runs_is_off_until_it_is_set_up(
    client: AsyncClient, app: FastAPI, started: list[tuple[str, list[str]]], unset: str
) -> None:
    app.state.settings = app.state.settings.model_copy(update={unset: " "})
    response = await _start_run(client, model_id=1, test_set="desk.v1")
    assert response.status_code == 503
    assert started == []


async def test_an_unreadable_scenario_map_is_unavailable(
    client: AsyncClient, started: list[tuple[str, list[str]]], monkeypatch: pytest.MonkeyPatch
) -> None:
    def _missing(uri: str) -> object:
        raise RuntimeError("scenario map not found")

    monkeypatch.setattr(admin_runs, "read_scenario_map", _missing)
    response = await _start_run(client, model_id=await _model(client), test_set="desk.v1")
    assert response.status_code == 503
    assert response.json()["detail"] == "the scenario map is unavailable"
    assert started == []


async def test_a_scenario_map_read_that_hangs_is_unavailable(
    client: AsyncClient, started: list[tuple[str, list[str]]], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(admin_runs, "_MAP_TIMEOUT_S", 0.01)

    def _hang(uri: str) -> object:
        time.sleep(0.2)
        return _MAP

    monkeypatch.setattr(admin_runs, "read_scenario_map", _hang)
    response = await _start_run(client, model_id=await _model(client), test_set="desk.v1")
    assert response.status_code == 503
    assert started == []


async def test_a_dropped_scenario_map_read_is_unavailable(
    client: AsyncClient, started: list[tuple[str, list[str]]], monkeypatch: pytest.MonkeyPatch
) -> None:
    def _drop(uri: str) -> object:
        raise ConnectionError("reset")

    monkeypatch.setattr(admin_runs, "read_scenario_map", _drop)
    response = await _start_run(client, model_id=await _model(client), test_set="desk.v1")
    assert response.status_code == 503
    assert started == []


async def test_a_refused_start_is_a_bad_gateway(
    client: AsyncClient, started: list[tuple[str, list[str]]], monkeypatch: pytest.MonkeyPatch
) -> None:
    def _refuse(job: str, args: list[str]) -> str:
        raise CorralStartError("Cloud Run refused to start the run (HTTP 403)")

    monkeypatch.setattr(admin_runs, "start_corral", _refuse)
    response = await _start_run(client, model_id=await _model(client), test_set="desk.v1")
    assert response.status_code == 502
    assert response.json()["detail"] == "Cloud Run refused to start the run (HTTP 403)"


async def test_a_start_that_hangs_is_a_bad_gateway(
    client: AsyncClient, started: list[tuple[str, list[str]]], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(admin_runs, "_START_TIMEOUT_S", 0.01)

    def _hang(job: str, args: list[str]) -> str:
        time.sleep(0.2)
        return "late"

    monkeypatch.setattr(admin_runs, "start_corral", _hang)
    response = await _start_run(client, model_id=await _model(client), test_set="desk.v1")
    assert response.status_code == 502
