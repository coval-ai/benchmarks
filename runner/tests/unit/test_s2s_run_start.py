# Copyright 2026 The Coval Benchmarks Authors
# SPDX-License-Identifier: Apache-2.0

"""Which of a test set's metrics a run asks Corral to score, given the ones that are on."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from coval_bench.db.metric_store import RegisteredMetric, switched_on
from coval_bench.db.registry_store import ModelRecord
from coval_bench.registries import Metric
from coval_bench.s2s.run_plan import RunPlan, run_plan
from coval_bench.s2s.run_start import CannotStart, run_start

_ALL_ON = frozenset(metric.value for metric in Metric)
_AGENTS = {"acme/talk-2": {"id": "a1", "provider": "acme", "registry_model": "talk"}}
_MAP = {
    "workflow-bank": {
        "v1": {
            "agents": _AGENTS,
            "personas": {"clean": {"id": "p1"}},
            "metric_ids": {"judge": "m1", "latency": "m2", "call_length": "m3"},
        }
    },
    "interruption-yield": {
        "v1": {
            "agents": _AGENTS,
            "personas": {"cue_caller": {"id": "p2"}},
            "metric_ids": {"gate": "m4", "yielded": "m5", "stop_latency": "m6"},
        }
    },
    "desk": {
        "v1": {
            "agents": _AGENTS,
            "personas": {"quiet": {"id": "p3"}},
            "metric_ids": {"latency": "m7"},
        }
    },
}
_RECORD = ModelRecord.model_validate(
    {
        "id": 1,
        "modality": "S2S",
        "provider": "acme",
        "model": "talk",
        "architecture": "speech-to-speech",
        "updated_at": datetime(2026, 12, 7, tzinfo=UTC),
    }
)


def _plan(test_set: str) -> RunPlan:
    plan = run_plan(_MAP, test_set)
    assert plan is not None
    return plan


def _without(*codes: Metric) -> frozenset[str]:
    return _ALL_ON - {code.value for code in codes}


def test_nothing_off_names_no_metrics() -> None:
    run = run_start(_RECORD, _plan("workflow-bank.v1"), collected=_ALL_ON)
    assert "--metrics" not in run.args
    assert run.metrics == ("judge", "latency", "call_length")


def test_a_sample_size_reaches_the_arguments() -> None:
    run = run_start(_RECORD, _plan("workflow-bank.v1"), collected=_ALL_ON, sample=2)
    assert run.args[-2:] == ("--sample", "2")


def test_a_metric_that_is_off_is_left_out() -> None:
    run = run_start(_RECORD, _plan("workflow-bank.v1"), collected=_without(Metric.V2V))
    assert run.args[-2:] == ("--metrics", "judge,call_length")
    assert run.metrics == ("judge", "call_length")


def test_a_metric_with_no_row_yet_counts_as_on() -> None:
    rows = [
        RegisteredMetric(code=m.value, display_name=m.value, visibility="coval", collected=True)
        for m in Metric
        if m is not Metric.V2V
    ]
    off = RegisteredMetric(
        code=Metric.CALL_LENGTH.value, display_name="x", visibility="coval", collected=False
    )
    rows = [off if row.code == off.code else row for row in rows]

    on = switched_on(rows)

    assert Metric.V2V.value in on
    assert Metric.CALL_LENGTH.value not in on


def test_a_metric_we_do_not_store_stays() -> None:
    run = run_start(
        _RECORD,
        _plan("interruption-yield.v1"),
        collected=_without(Metric.INTERRUPTION_YIELDED),
    )
    assert run.metrics == ("gate", "stop_latency")


def test_a_run_that_cannot_be_stored_is_refused() -> None:
    off = _without(Metric.INTERRUPTION_CUE_LANDED)
    with pytest.raises(CannotStart, match="only stored with gate, which is switched off"):
        run_start(_RECORD, _plan("interruption-yield.v1"), collected=off)


def test_the_judge_can_be_off_where_call_length_anchors_the_run() -> None:
    off = _without(Metric.WORKFLOW_ADHERENCE)
    run = run_start(_RECORD, _plan("workflow-bank.v1"), collected=off)
    assert run.metrics == ("latency", "call_length")


def test_the_anchor_off_refuses_the_run() -> None:
    off = _without(Metric.CALL_LENGTH)
    with pytest.raises(CannotStart, match="only stored with call_length, which is switched off"):
        run_start(_RECORD, _plan("workflow-bank.v1"), collected=off)


def test_naming_a_metric_that_is_off_is_refused() -> None:
    with pytest.raises(CannotStart, match="latency is switched off"):
        run_start(
            _RECORD,
            _plan("workflow-bank.v1"),
            metrics=["judge", "latency"],
            collected=_without(Metric.V2V),
        )


def test_without_the_switches_every_named_metric_is_scored() -> None:
    run = run_start(_RECORD, _plan("workflow-bank.v1"), metrics=["judge", "latency"])
    assert run.metrics == ("judge", "latency")


def test_a_run_with_every_metric_off_is_refused() -> None:
    with pytest.raises(CannotStart, match="every metric desk.v1 lists is switched off"):
        run_start(_RECORD, _plan("desk.v1"), collected=_without(Metric.V2V))
