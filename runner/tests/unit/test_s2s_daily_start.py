# Copyright 2026 The Coval Benchmarks Authors
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for starting the day's S2S runs."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import Any

import click
import pytest
from click.testing import CliRunner

from coval_bench.config import Settings
from coval_bench.db.registry_store import ModelRecord
from coval_bench.registries import Metric
from coval_bench.s2s import daily_start as module
from coval_bench.s2s.corral_start import CorralStartError, Execution
from coval_bench.s2s.daily_start import (
    Started,
    daily_models,
    planned_runs,
    sample_sizes,
    start_runs,
)
from coval_bench.s2s.run_plan import RunPlan, run_plan
from coval_bench.s2s.run_start import RunStart

_JOB = "projects/p/locations/r/jobs/harness"
_NOW = datetime(2026, 12, 2, tzinfo=UTC)
_DAY = "2026-12-02"
_ALL_ON = frozenset(metric.value for metric in Metric)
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
    args = ("benchmark", "--assets", test_set, "--s2s", model, "--personas", "all")
    return RunStart(model, test_set, ("quiet",), ("judge",), args)


def _listed(
    name: str,
    args: tuple[str, ...],
    *,
    finished: bool = False,
    created: str = f"{_DAY}T09:00:00Z",
) -> Execution:
    return Execution(name, args, created, finished)


_OTHER = ("benchmark", "--assets", "desk.v1", "--s2s", "other/one", "--personas", "all")
_BUSY = [_listed("a", _OTHER), _listed("b", _OTHER)]


def test_only_collected_native_s2s_models_run_daily() -> None:
    records = [
        _record("zeta", 1),
        _record("off", 2, latency=False, quality=False),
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


def test_only_the_test_set_given_a_size_is_sampled() -> None:
    plans = [_plan("desk.v1"), _plan("desk.v3")]
    runs, _ = planned_runs([_record("talk")], plans, None, samples={"desk.v3": 1})
    assert "--sample" not in runs[0].args
    assert runs[1].args[-2:] == ("--sample", "1")


def test_sample_sizes_are_read_per_test_set() -> None:
    assert sample_sizes(["desk.v3=2"], ["desk.v1", "desk.v3"]) == {"desk.v3": 2}


@pytest.mark.parametrize("sample", ["desk.v2=1", "desk.v1=0", "desk.v1=many", "desk.v1"])
def test_a_sample_size_that_makes_no_sense_is_refused(sample: str) -> None:
    with pytest.raises(click.ClickException):
        sample_sizes([sample], ["desk.v1"])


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
    """Fake Cloud Run. A model in ``refused`` fails to start; with ``heals`` set, only until
    the next sleep. A model in ``unanswered`` gets a start that may have gone through."""
    state: dict[str, Any] = {
        "listings": [],
        "then": [],
        "starts": [],
        "sleeps": [],
        "now": 0.0,
        "refused": set(),
        "unanswered": set(),
        "heals": False,
    }

    def _executions(job: str) -> Any:
        listing = state["listings"].pop(0) if state["listings"] else state["then"]
        if isinstance(listing, Exception):
            raise listing
        return iter(listing)

    def _start(job: str, args: list[str]) -> str:
        if state["refused"] & set(args):
            raise CorralStartError(
                "Cloud Run refused to start the run (HTTP 403)", nothing_started=True
            )
        if state["unanswered"] & set(args):
            raise CorralStartError("Cloud Run did not answer in time; the run may have started")
        state["starts"].append(args)
        return f"harness-{len(state['starts'])}"

    monkeypatch.setattr(module, "executions", _executions)
    monkeypatch.setattr(module, "start_corral", _start)
    return state


def _start_runs(
    state: dict[str, Any], runs: list[RunStart], at_once: int = 2, **kw: Any
) -> Started:
    def _sleep(seconds: float) -> None:
        state["sleeps"].append(seconds)
        state["now"] += seconds
        if state["heals"]:
            state["refused"] = set()

    return start_runs(
        _JOB, runs, at_once, day=_DAY, sleep=_sleep, clock=lambda: float(state["now"]), **kw
    )


def test_runs_start_when_a_slot_is_free(cloud_run: dict[str, Any]) -> None:
    done = _start_runs(cloud_run, [_run()])
    assert done.started == [
        {"model": "acme/talk-2", "test_set": "desk.v1", "execution": "harness-1"}
    ]
    assert cloud_run["sleeps"] == []


def test_a_full_job_is_waited_on_whoever_started_its_runs(cloud_run: dict[str, Any]) -> None:
    cloud_run["listings"] = [_BUSY, _BUSY, _BUSY[:1]]
    done = _start_runs(cloud_run, [_run()])
    assert len(done.started) == 1
    assert cloud_run["sleeps"] == [module.POLL_S, module.POLL_S]


def test_a_job_that_stays_full_stops_the_pass(cloud_run: dict[str, Any]) -> None:
    cloud_run["then"] = _BUSY
    done = _start_runs(cloud_run, [_run(), _run("acme/base-1")])
    assert done.stopped == "no slot came free in 120 minutes"
    assert [entry["model"] for entry in done.not_tried] == ["acme/talk-2", "acme/base-1"]
    assert cloud_run["starts"] == []
    assert sum(cloud_run["sleeps"]) == module.WAIT_S


def test_a_run_already_going_is_skipped(cloud_run: dict[str, Any]) -> None:
    cloud_run["listings"] = [[_listed("harness-live1", _run().args)]]
    done = _start_runs(cloud_run, [_run()])
    assert done.started == []
    assert done.skipped[0]["reason"] == "already running as harness-live1"
    assert cloud_run["starts"] == []


def test_a_narrower_run_of_the_same_pair_does_not_stand_in(cloud_run: dict[str, Any]) -> None:
    narrow = (*_run().args[:-1], "quiet")
    cloud_run["listings"] = [[_listed("harness-part1", narrow)]]
    done = _start_runs(cloud_run, [_run()])
    assert len(done.started) == 1
    assert done.skipped == []


def test_a_run_that_already_ran_today_is_not_started_again(cloud_run: dict[str, Any]) -> None:
    cloud_run["then"] = [_listed("harness-done1", _run().args, finished=True)]
    done = _start_runs(cloud_run, [_run()])
    assert done.skipped[0]["reason"] == "already ran today as harness-done1"
    assert cloud_run["starts"] == []
    assert len(_start_runs(cloud_run, [_run()], rerun=True).started) == 1


def test_an_earlier_days_run_does_not_stand_in(cloud_run: dict[str, Any]) -> None:
    earlier = _listed("harness-old01", _run().args, finished=True, created="2026-12-01T09:00:00Z")
    cloud_run["then"] = [earlier]
    assert len(_start_runs(cloud_run, [_run()]).started) == 1


def test_a_start_cloud_run_does_not_list_yet_still_takes_a_slot(
    cloud_run: dict[str, Any],
) -> None:
    first = _listed("harness-1", _run().args)
    cloud_run["listings"] = [[], [], [first]]
    cloud_run["then"] = [_listed("harness-1", _run().args, finished=True)]
    done = _start_runs(cloud_run, [_run(), _run("acme/base-1")], at_once=1)
    assert [entry["model"] for entry in done.started] == ["acme/talk-2", "acme/base-1"]
    assert cloud_run["sleeps"] == [module.POLL_S, module.POLL_S]


def test_a_start_that_fails_twice_does_not_stop_the_rest(cloud_run: dict[str, Any]) -> None:
    cloud_run["refused"] = {"acme/talk-2"}
    done = _start_runs(cloud_run, [_run(), _run("acme/base-1")])
    assert [entry["model"] for entry in done.failed] == ["acme/talk-2"]
    assert [entry["model"] for entry in done.started] == ["acme/base-1"]
    assert cloud_run["sleeps"] == [module.POLL_S]


def test_a_start_that_fails_once_is_tried_again(cloud_run: dict[str, Any]) -> None:
    cloud_run["refused"] = {"acme/talk-2"}
    cloud_run["heals"] = True
    done = _start_runs(cloud_run, [_run()])
    assert len(done.started) == 1
    assert done.failed == []


def test_a_start_that_may_have_gone_through_is_not_tried_again(
    cloud_run: dict[str, Any],
) -> None:
    cloud_run["unanswered"] = {"acme/talk-2"}
    done = _start_runs(cloud_run, [_run(), _run("acme/base-1")])
    assert [entry["model"] for entry in done.failed] == ["acme/talk-2"]
    assert [entry["model"] for entry in done.started] == ["acme/base-1"]
    assert cloud_run["sleeps"] == []


def test_a_start_that_may_have_gone_through_still_takes_a_slot(
    cloud_run: dict[str, Any],
) -> None:
    cloud_run["unanswered"] = {"acme/talk-2"}
    done = _start_runs(cloud_run, [_run(), _run("acme/base-1")], at_once=1)
    assert [entry["model"] for entry in done.started] == ["acme/base-1"]
    assert sum(cloud_run["sleeps"]) > module.UNLISTED_S


def test_a_listing_that_dies_during_a_retry_stops_the_pass(cloud_run: dict[str, Any]) -> None:
    cloud_run["refused"] = {"acme/talk-2"}
    cloud_run["listings"] = [[], *[CorralStartError("could not check")] * module.LIST_TRIES]
    done = _start_runs(cloud_run, [_run(), _run("acme/base-1")])
    assert done.stopped == "could not check"
    assert done.failed == []
    assert [entry["model"] for entry in done.not_tried] == ["acme/talk-2", "acme/base-1"]


def test_a_failed_start_that_did_go_through_is_not_started_twice(
    cloud_run: dict[str, Any],
) -> None:
    cloud_run["refused"] = {"acme/talk-2"}
    cloud_run["heals"] = True
    cloud_run["listings"] = [[], [_listed("harness-live1", _run().args)]]
    done = _start_runs(cloud_run, [_run()])
    assert done.skipped[0]["reason"] == "already running as harness-live1"
    assert cloud_run["starts"] == []


def test_a_listing_that_keeps_failing_stops_the_pass(cloud_run: dict[str, Any]) -> None:
    cloud_run["listings"] = [CorralStartError("could not check")] * module.LIST_TRIES
    done = _start_runs(cloud_run, [_run(), _run("acme/base-1")])
    assert done.stopped == "could not check"
    assert done.started == []
    assert len(done.not_tried) == 2
    assert cloud_run["starts"] == []


def test_a_listing_that_recovers_carries_on(cloud_run: dict[str, Any]) -> None:
    cloud_run["listings"] = [CorralStartError("could not check"), []]
    done = _start_runs(cloud_run, [_run()])
    assert len(done.started) == 1
    assert done.stopped is None


@pytest.fixture
def command(monkeypatch: pytest.MonkeyPatch, cloud_run: dict[str, Any]) -> dict[str, Any]:
    settings = Settings.model_construct(
        log_level="INFO", corral_job=_JOB, s2s_scenario_map_uri="gs://maps/map.json"
    )

    async def _collected(_: Settings) -> tuple[list[ModelRecord], frozenset[str]]:
        return [_record("talk")], _ALL_ON

    monkeypatch.setattr(module, "get_settings", lambda: settings)
    monkeypatch.setattr(module, "configure_logging", lambda level: None)
    monkeypatch.setattr(module, "read_scenario_map", lambda uri: _MAP)
    monkeypatch.setattr(module, "runnable_models", lambda uri: None)
    monkeypatch.setattr(module, "_collected", _collected)
    monkeypatch.setattr(module, "POLL_S", 0.0)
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
    assert summary["catalog_checked"] is False


def test_a_dry_run_prints_the_arguments_and_starts_nothing(command: dict[str, Any]) -> None:
    result = CliRunner().invoke(module.start_s2s_daily, ["--test-set", "desk.v1", "--dry-run"])
    assert result.exit_code == 0, result.output
    assert command["starts"] == []
    lines = [json.loads(line) for line in result.output.splitlines() if line.startswith("{")]
    assert [line["args"] for line in lines if line["event"] == "would_start"] == [
        ["benchmark", "--assets", "desk.v1", "--s2s", "acme/talk-2", "--personas", "all"]
    ]
    assert lines[-1]["runs"] == 1


def test_an_unknown_test_set_fails_before_anything_starts(command: dict[str, Any]) -> None:
    result = CliRunner().invoke(module.start_s2s_daily, ["--test-set", "desk.v9"])
    assert result.exit_code != 0
    assert "the scenario map has no test set desk.v9" in result.output
    assert command["starts"] == []


def test_the_command_passes_when_some_runs_start_and_reports_the_rest(
    command: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    async def _collected(_: Settings) -> tuple[list[ModelRecord], frozenset[str]]:
        return [_record("talk"), _record("base-1", 2)], _ALL_ON

    monkeypatch.setattr(module, "_collected", _collected)
    command["refused"] = {"acme/talk-2"}
    result = CliRunner().invoke(module.start_s2s_daily, ["--test-set", "desk.v1"])
    assert result.exit_code == 0, result.output
    summary = _last_line(result.output)
    assert [entry["model"] for entry in summary["failed"]] == ["acme/talk-2"]
    assert [entry["model"] for entry in summary["started"]] == ["acme/base-1"]


def test_the_command_fails_when_nothing_could_start(command: dict[str, Any]) -> None:
    command["refused"] = {"acme/talk-2"}
    result = CliRunner().invoke(module.start_s2s_daily, ["--test-set", "desk.v1"])
    assert result.exit_code != 0
    assert "no run could be started" in result.output


def test_the_command_fails_when_the_pass_stops(command: dict[str, Any]) -> None:
    command["listings"] = [CorralStartError("could not check")] * module.LIST_TRIES
    result = CliRunner().invoke(module.start_s2s_daily, ["--test-set", "desk.v1"])
    assert result.exit_code != 0
    assert "the pass stopped with 1 runs never tried: could not check" in result.output


def test_the_command_fails_when_every_run_is_skipped(
    command: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    async def _collected(_: Settings) -> tuple[list[ModelRecord], frozenset[str]]:
        return [_record("new-1")], _ALL_ON

    monkeypatch.setattr(module, "_collected", _collected)
    result = CliRunner().invoke(module.start_s2s_daily, ["--test-set", "desk.v1"])
    assert result.exit_code != 0
    assert "no run can be started" in result.output
    assert command["starts"] == []


def test_the_command_needs_its_settings(
    command: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = Settings.model_construct(log_level="INFO", corral_job="", s2s_scenario_map_uri="")
    monkeypatch.setattr(module, "get_settings", lambda: settings)
    result = CliRunner().invoke(module.start_s2s_daily, ["--test-set", "desk.v1"])
    assert result.exit_code != 0
    assert "must both be set" in result.output
