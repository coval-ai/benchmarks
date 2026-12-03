# Copyright 2026 The Coval Benchmarks Authors
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for coval_bench.telemetry."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import pytest
import requests
from opentelemetry.sdk.metrics.export import InMemoryMetricReader, NumberDataPoint

from coval_bench import telemetry
from coval_bench.config import Settings
from coval_bench.db.models import Benchmark, Result, ResultStatus


@pytest.fixture(autouse=True)
def _reset_metrics() -> Iterator[None]:
    yield
    telemetry.shutdown_metrics()


def _settings(**overrides: Any) -> Settings:
    return Settings(database_url="postgresql://u:p@localhost:5432/x", **overrides)


Labels = tuple[tuple[str, str], ...]


def counter_points(reader: InMemoryMetricReader) -> dict[str, dict[Labels, int]]:
    """``{counter name: {sorted attribute pairs: value}}`` for every exported point."""
    data = reader.get_metrics_data()
    out: dict[str, dict[Labels, int]] = {}
    if data is None:
        return out
    for rm in data.resource_metrics:
        for sm in rm.scope_metrics:
            for metric in sm.metrics:
                for point in metric.data.data_points:
                    assert isinstance(point, NumberDataPoint)
                    labels = tuple(sorted((k, str(v)) for k, v in (point.attributes or {}).items()))
                    out.setdefault(metric.name, {})[labels] = int(point.value)
    return out


def sums(reader: InMemoryMetricReader, name: str) -> dict[Labels, int]:
    return counter_points(reader).get(name, {})


def _row(provider: str, model: str, metric: str, status: ResultStatus) -> Result:
    return Result(
        run_id=1,
        provider=provider,
        model=model,
        benchmark=Benchmark.STT,
        metric_type=metric,
        metric_value=1.0 if status is ResultStatus.SUCCESS else None,
        metric_units=None,
        status=status,
        error=None if status is ResultStatus.SUCCESS else "boom",
    )


def test_unconfigured_recording_is_a_noop() -> None:
    telemetry.configure_metrics(_settings())
    telemetry.record_item(kind="STT", provider="deepgram", model="nova-3", result="ok")


def test_counters_carry_lowercase_labels() -> None:
    reader = InMemoryMetricReader()
    telemetry.configure_metrics(_settings(), readers=[reader])

    telemetry.record_item(kind="STT", provider="Deepgram", model="Nova-3", result="ok")
    telemetry.record_item(kind="STT", provider="Deepgram", model="Nova-3", result="ok")
    telemetry.record_item(kind="TTS", provider="rime", model="arcana", result="error")

    items = sums(reader, telemetry.ITEMS_COUNTER)
    assert (
        items[(("kind", "stt"), ("model", "nova-3"), ("provider", "deepgram"), ("result", "ok"))]
        == 2
    )
    assert (
        items[(("kind", "tts"), ("model", "arcana"), ("provider", "rime"), ("result", "error"))]
        == 1
    )


def test_resource_names_the_service() -> None:
    reader = InMemoryMetricReader()
    telemetry.configure_metrics(_settings(otel_deployment_environment="staging"), readers=[reader])
    telemetry.record_item(kind="STT", provider="deepgram", model="nova-3", result="ok")
    data = reader.get_metrics_data()
    assert data is not None
    attrs = data.resource_metrics[0].resource.attributes
    assert attrs["service.name"] == telemetry.SERVICE_NAME
    assert attrs["deployment.environment"] == "staging"
    assert attrs["service.instance.id"]


def test_item_result_needs_one_success() -> None:
    ok = _row("deepgram", "nova-3", "ttft", ResultStatus.SUCCESS)
    bad = _row("deepgram", "nova-3", "wer", ResultStatus.FAILED)
    assert telemetry.item_result([ok, bad], ResultStatus) == "ok"
    assert telemetry.item_result([bad, bad], ResultStatus) == "error"
    assert telemetry.item_result([], ResultStatus) is None


def test_shutdown_is_idempotent() -> None:
    telemetry.shutdown_metrics()
    telemetry.configure_metrics(_settings(), readers=[InMemoryMetricReader()])
    telemetry.shutdown_metrics()
    telemetry.shutdown_metrics()
    telemetry.record_item(kind="STT", provider="deepgram", model="nova-3", result="ok")


def test_console_exporter_configures() -> None:
    telemetry.configure_metrics(_settings(otel_metrics_exporter="console"))
    assert telemetry._provider is not None


def test_gcp_exporter_posts_to_the_telemetry_api(monkeypatch: pytest.MonkeyPatch) -> None:
    posted: list[str] = []

    class _Session(requests.Session):
        def __init__(self, credentials: object) -> None:
            super().__init__()

        def request(
            self, method: str | bytes, url: str | bytes, *args: Any, **kwargs: Any
        ) -> requests.Response:
            posted.append(str(url))
            response = requests.Response()
            response.status_code = 200
            return response

    monkeypatch.setattr("google.auth.default", lambda: (object(), "project"))
    monkeypatch.setattr("google.auth.transport.requests.AuthorizedSession", _Session)

    telemetry.configure_metrics(_settings(otel_metrics_exporter="gcp"))
    telemetry.record_probe(kind="stt", provider="deepgram", model="nova-3", outcome="ok")
    telemetry.shutdown_metrics()

    assert posted == ["https://telemetry.googleapis.com/v1/metrics"]


@pytest.mark.parametrize(
    ("error", "ours", "expected"),
    [
        (None, False, "ok"),
        ("server rejected WebSocket connection: HTTP 401", False, "auth"),
        ("task_failed: [1008] insufficient balance", False, "credit"),
        ("429 Too Many Requests", False, "rate_limit"),
        ("upstream 503", False, "provider"),
        ("TTFA measured over a cold connection", True, "ours"),
        ("whisper: 429 Too Many Requests", True, "rate_limit"),
    ],
)
def test_an_outcome_names_what_went_wrong(error: str | None, ours: bool, expected: str) -> None:
    assert telemetry.outcome(error, ours=ours) == expected


def test_a_status_code_names_a_key_failure_the_error_text_does_not() -> None:
    assert telemetry.outcome("request failed") == "provider"
    assert telemetry.outcome("request failed", status_code=401) == "auth"


def test_probe_and_sweep_outcomes_are_counted_and_the_queue_is_reported() -> None:
    reader = InMemoryMetricReader()
    telemetry.configure_metrics(_settings(), readers=[reader])

    telemetry.record_probe(kind="STT", provider="Deepgram", model="Nova-3", outcome="ok")
    telemetry.record_sweep_item(kind="tts", provider="rime", model="arcana", outcome="credit")
    telemetry.record_sweep_queued(kind="TTS", queued=12)
    telemetry.record_sweep_queued(kind="TTS", queued=7)

    assert sums(reader, telemetry.PROBES_COUNTER) == {
        (("kind", "stt"), ("model", "nova-3"), ("outcome", "ok"), ("provider", "deepgram")): 1
    }
    assert sums(reader, telemetry.SWEEP_ITEMS_COUNTER) == {
        (("kind", "tts"), ("model", "arcana"), ("outcome", "credit"), ("provider", "rime")): 1
    }
    assert sums(reader, telemetry.SWEEP_QUEUED_GAUGE) == {(("kind", "tts"),): 7}
