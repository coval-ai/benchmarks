# Copyright 2026 The Coval Benchmarks Authors
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for starting the day's S2S runs."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import Any

import pytest
from click.testing import CliRunner

from coval_bench.config import Settings
from coval_bench.db.registry_store import ModelRecord
from coval_bench.s2s import daily_start as module
from coval_bench.s2s.corral_start import CorralStartError
from coval_bench.s2s.daily_start import daily_models, planned_runs, start_runs
from coval_bench.s2s.run_plan import RunPlan, run_plan
from coval_bench.s2s.run_start import RunStart

_JOB = "projects/p/locations/r/jobs/harness"
_NOW = datetime(2026, 12, 2, tzinfo=UTC)
_MAP = {
    "desk": {
        "v1": {
            "agents": {
                "acme/talk-2": {"id": "a1", "provider": "acme", "registry_model": "talk"},
                "acme/base-1": {"id": "a2", "provider": "acme", "registry_model": "base-1"},
            },
            "personas": {"quiet": {"id": "p1"}, "noisy": {"id": "p2"}},
            "metric_ids": {"judge": "m1"},
        },
        "v3": {
            "agents": {"acme/holder": {"id": "a3", "provider": "acme", "registry_model": "holder"}},
            "personas": {"quiet": {"id": "p1"}},
            "metric_ids": {"latency": "m2"},
        },
    }
}


def _record(model: str, model_id: int = 1, **fields: Any) -> ModelRecord:
    return ModelRecord.model_validate(
        {
            "id": model_id,
            "modality": "S2S",
            "provider": "acme",
            "model": model,
            "architecture": "speech-to-speech",
            "updated_at": _NOW,
            **fields,
        }
    )


def _plan(test_set: str) -> RunPlan:
    plan = run_plan(_MAP, test_set)
    assert plan is not None
    return plan


def _run(model: str = "acme/talk-2", test_set: str = "desk.v1") -> RunStart:
    return RunStart(model, test_set, ("quiet",), ("judge",), ("benchmark", "--s2s", model))


def test_only_collected_native_s2s_models_run_daily() -> None:
    records = [
        _record("zeta", 1),
        _record("off", 2, collected=False),
        _record("cascade", 3, architecture="cascaded"),
        _record("phone", 4, orchestration="platform"),
        _record("words", 5, modality="STT", architecture=None),
        _record("alpha", 6),
    ]
    assert [record.model for record in daily_models(records)] == ["alpha", "zeta"]


def test_each_model_is_planned_on_each_test_set() -> None:
    runs, skipped = planned_runs([_record("talk")], [_plan("desk.v1"), _plan("desk.v3")], None)
    assert [(run.model, run.test_set) for run in runs] == [
        ("acme/talk-2", "desk.v1"),
        ("acme/talk", "desk.v3"),
    ]
    assert runs[1].args[-4:] == ("--prompt-from", "acme/holder", "--personas", "all")
    assert skipped == []


def test_a_model_that_cannot_start_is_skipped_with_the_reason() -> None:
    runs, skipped = planned_runs([_record("new-1")], [_plan("desk.v1")], None)
    assert runs == []
    assert skipped == [
        {
            "model": "acme/new-1",
            "test_set": "desk.v1",
            "reason": "acme/new-1 has no agent on desk.v1 to take its prompt from",
        }
    ]


def test_a_model_outside_the_catalog_is_skipped() -> None:
    runs, skipped = planned_runs([_record("talk")], [_plan("desk.v1")], frozenset({"acme/base-1"}))
    assert runs == []
    assert skipped[0]["reason"] == "Corral's catalog has no acme/talk-2"


@pytest.fixture
def cloud_run(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    state: dict[str, Any] = {"listings": [], "starts": [], "sleeps": []}

    def _unfinished(job: str) -> list[tuple[str, object, object]]:
        listing = state["listings"].pop(0) if state["listings"] else []
        if isinstance(listing, Exception):
            raise listing
        return list(listing)

    def _start(job: str, args: list[str]) -> str:
        state["starts"].append(args)
        return f"harness-{len(state['starts'])}"

    monkeypatch.setattr(module, "unfinished_executions", _unfinished)
    monkeypatch.setattr(module, "start_corral", _start)
    return state


def test_runs_start_when_a_slot_is_free(cloud_run: dict[str, Any]) -> None:
    done = start_runs(_JOB, [_run()], 2, cloud_run["sleeps"].append)
    assert done.started == [
        {"model": "acme/talk-2", "test_set": "desk.v1", "execution": "harness-1"}
    ]
    assert cloud_run["sleeps"] == []


def test_a_full_job_is_waited_on_whoever_started_its_runs(cloud_run: dict[str, Any]) -> None:
    busy = [("a", "other/one", "desk.v1"), ("b", "other/two", "desk.v1")]
    cloud_run["listings"] = [busy, busy, busy[:1]]
    done = start_runs(_JOB, [_run()], 2, cloud_run["sleeps"].append)
    assert len(done.started) == 1
    assert cloud_run["sleeps"] == [module.POLL_S, module.POLL_S]


def test_a_run_already_going_is_skipped(cloud_run: dict[str, Any]) -> None:
    cloud_run["listings"] = [[("harness-live1", "acme/talk-2", "desk.v1")]]
    done = start_runs(_JOB, [_run()], 2, cloud_run["sleeps"].append)
    assert done.started == []
    assert done.skipped[0]["reason"] == "already running as harness-live1"
    assert cloud_run["starts"] == []


def test_a_start_that_fails_does_not_stop_the_rest(
    cloud_run: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    def _start(job: str, args: list[str]) -> str:
        if "acme/talk-2" in args:
            raise CorralStartError("Cloud Run refused to start the run (HTTP 403)")
        return "harness-9"

    monkeypatch.setattr(module, "start_corral", _start)
    done = start_runs(_JOB, [_run(), _run("acme/base-1")], 2, cloud_run["sleeps"].append)
    assert [entry["model"] for entry in done.failed] == ["acme/talk-2"]
    assert [entry["model"] for entry in done.started] == ["acme/base-1"]


def test_a_listing_that_keeps_failing_stops_the_pass(cloud_run: dict[str, Any]) -> None:
    cloud_run["listings"] = [CorralStartError("could not check")] * module.LIST_TRIES
    done = start_runs(_JOB, [_run(), _run("acme/base-1")], 2, cloud_run["sleeps"].append)
    assert done.stopped == "could not check"
    assert done.started == []
    assert cloud_run["starts"] == []


def test_a_listing_that_recovers_carries_on(cloud_run: dict[str, Any]) -> None:
    cloud_run["listings"] = [CorralStartError("could not check"), []]
    done = start_runs(_JOB, [_run()], 2, cloud_run["sleeps"].append)
    assert len(done.started) == 1
    assert done.stopped is None


@pytest.fixture
def command(monkeypatch: pytest.MonkeyPatch, cloud_run: dict[str, Any]) -> dict[str, Any]:
    settings = Settings.model_construct(
        log_level="INFO", corral_job=_JOB, s2s_scenario_map_uri="gs://maps/map.json"
    )

    async def _collected(_: Settings) -> list[ModelRecord]:
        return [_record("talk")]

    monkeypatch.setattr(module, "get_settings", lambda: settings)
    monkeypatch.setattr(module, "configure_logging", lambda level: None)
    monkeypatch.setattr(module, "read_scenario_map", lambda uri: _MAP)
    monkeypatch.setattr(module, "catalog_models", lambda: None)
    monkeypatch.setattr(module, "_collected", _collected)
    return cloud_run


def _last_line(output: str) -> dict[str, Any]:
    parsed: dict[str, Any] = json.loads(output.strip().splitlines()[-1])
    return parsed


def test_the_command_starts_each_run_and_reports(command: dict[str, Any]) -> None:
    result = CliRunner().invoke(module.start_s2s_daily, ["--test-set", "desk.v1"])
    assert result.exit_code == 0, result.output
    assert len(command["starts"]) == 1
    summary = _last_line(result.output)
    assert summary["event"] == "s2s_daily_done"
    assert summary["started"][0]["execution"] == "harness-1"


def test_a_dry_run_prints_the_arguments_and_starts_nothing(command: dict[str, Any]) -> None:
    result = CliRunner().invoke(module.start_s2s_daily, ["--test-set", "desk.v1", "--dry-run"])
    assert result.exit_code == 0, result.output
    assert command["starts"] == []
    lines = [json.loads(line) for line in result.output.strip().splitlines()]
    assert lines[0] == {
        "event": "would_start",
        "args": ["benchmark", "--assets", "desk.v1", "--s2s", "acme/talk-2", "--personas", "all"],
    }
    assert lines[-1]["runs"] == 1


def test_an_unknown_test_set_fails_before_anything_starts(command: dict[str, Any]) -> None:
    result = CliRunner().invoke(module.start_s2s_daily, ["--test-set", "desk.v9"])
    assert result.exit_code != 0
    assert "the scenario map has no test set desk.v9" in result.output
    assert command["starts"] == []


def test_the_command_fails_when_nothing_could_start(
    command: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    def _refuse(job: str, args: list[str]) -> str:
        raise CorralStartError("Cloud Run refused to start the run (HTTP 403)")

    monkeypatch.setattr(module, "start_corral", _refuse)
    result = CliRunner().invoke(module.start_s2s_daily, ["--test-set", "desk.v1"])
    assert result.exit_code != 0
    assert "no run could be started" in result.output


def test_the_command_needs_its_settings(
    command: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = Settings.model_construct(log_level="INFO", corral_job="", s2s_scenario_map_uri="")
    monkeypatch.setattr(module, "get_settings", lambda: settings)
    result = CliRunner().invoke(module.start_s2s_daily, ["--test-set", "desk.v1"])
    assert result.exit_code != 0
    assert "must both be set" in result.output
