# Copyright 2026 The Coval Benchmarks Authors
# SPDX-License-Identifier: Apache-2.0

"""Reading a test set's run plan, and starting the Corral job with its arguments."""

from __future__ import annotations

from typing import Any

import httpx
import pytest

from coval_bench.s2s import corral_start
from coval_bench.s2s.corral_start import (
    CorralStartError,
    catalog_models,
    corral_args,
    model_lists,
    runnable_models,
    running_execution,
    start_corral,
)
from coval_bench.s2s.run_plan import run_plan

_JOB = "projects/p/locations/r/jobs/harness"
_MAP = {
    "desk": {
        "v1": {
            "agents": {
                "acme/talk-2": {"id": "a1", "provider": "acme", "registry_model": "talk"},
                "acme/talk-3": {"id": "a2", "provider": "acme", "registry_model": "talk-3"},
            },
            "personas": {"quiet": {"id": "p1"}, "noisy": {"id": "p2"}},
            "metric_ids": {"judge": "m1", "latency": "m2"},
        },
        "v2": {"system_prompt_uri": "gs://b/prompt.txt", "tools_uri": "gs://b/tools.json"},
        "v3": {"agents": {"acme/holder": {"provider": "acme", "registry_model": "holder"}}},
        "v4": {"system_prompt_uri": "gs://b/prompt.txt"},
    }
}


class _Credentials:
    token = "fake"  # noqa: S105

    def refresh(self, request: Any) -> None:
        return None


@pytest.fixture(autouse=True)
def _credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("google.auth.default", lambda scopes: (_Credentials(), "p"))
    corral_start._catalog.clear()


def test_a_plan_lists_what_the_test_set_has() -> None:
    plan = run_plan(_MAP, "desk.v1")
    assert plan is not None
    assert plan.personas == ("quiet", "noisy")
    assert plan.metrics == ("judge", "latency")
    assert plan.prompt_holder is None
    assert not plan.has_prompt_file


def test_a_plan_knows_a_test_set_with_its_own_prompt_file() -> None:
    plan = run_plan(_MAP, "desk.v2")
    assert plan is not None
    assert plan.has_prompt_file
    assert plan.prompt_holder is None


def test_a_prompt_file_needs_no_tools() -> None:
    plan = run_plan(_MAP, "desk.v4")
    assert plan is not None
    assert plan.has_prompt_file


def test_a_test_sets_only_agent_holds_its_prompt() -> None:
    plan = run_plan(_MAP, "desk.v3")
    assert plan is not None
    assert plan.prompt_holder == "acme/holder"


@pytest.mark.parametrize("test_set", ["desk.v9", "other.v1", "desk", "", "."])
def test_an_unknown_test_set_has_no_plan(test_set: str) -> None:
    assert run_plan(_MAP, test_set) is None


def test_a_malformed_entry_is_an_error() -> None:
    with pytest.raises(ValueError, match="desk.v1 is malformed"):
        run_plan({"desk": {"v1": {"agents": {"acme/talk-2": {}}}}}, "desk.v1")


def test_a_registry_model_has_the_agent_that_names_it() -> None:
    plan = run_plan(_MAP, "desk.v1")
    assert plan is not None
    assert plan.agent_for("acme", "talk") == "acme/talk-2"
    assert plan.agent_for("acme", "talk-3") == "acme/talk-3"


def test_another_provider_or_model_has_no_agent() -> None:
    plan = run_plan(_MAP, "desk.v1")
    assert plan is not None
    assert plan.agent_for("other", "talk") is None
    assert plan.agent_for("acme", "talk-2") is None
    assert plan.agent_for("acme", "new-1") is None


def test_an_agent_without_a_provider_is_no_ones() -> None:
    plan = run_plan({"desk": {"v1": {"agents": {"talk": {"registry_model": "talk"}}}}}, "desk.v1")
    assert plan is not None
    assert plan.agent_for("acme", "talk") is None


def test_args_default_to_every_persona_and_name_nothing_else() -> None:
    assert corral_args(model="acme/talk-2", test_set="desk.v1") == [
        "benchmark",
        "--assets",
        "desk.v1",
        "--s2s",
        "acme/talk-2",
        "--personas",
        "all",
    ]


def test_args_name_a_sample_size() -> None:
    args = corral_args(model="acme/talk-2", test_set="desk.v1", sample=1)
    assert args[-2:] == ["--sample", "1"]


def test_args_carry_what_was_named() -> None:
    args = corral_args(
        model="acme/new-1",
        test_set="desk.v1",
        personas=["quiet", "noisy"],
        metrics=["judge"],
        prompt_from="acme/talk-2",
    )
    assert args == [
        "benchmark",
        "--assets",
        "desk.v1",
        "--s2s",
        "acme/new-1",
        "--prompt-from",
        "acme/talk-2",
        "--personas",
        "quiet,noisy",
        "--metrics",
        "judge",
    ]


def test_starting_sends_the_arguments_and_returns_the_execution(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sent: list[tuple[str, Any]] = []

    def _post(url: str, **kwargs: Any) -> httpx.Response:
        sent.append((url, kwargs["json"]))
        body = {"name": "op", "metadata": {"name": f"{_JOB}/executions/harness-abc12"}}
        return httpx.Response(200, json=body, request=httpx.Request("POST", url))

    monkeypatch.setattr(httpx, "post", _post)
    args = ["benchmark", "--s2s", "acme/talk-2"]
    assert start_corral(_JOB, args) == "harness-abc12"
    assert sent == [
        (
            f"https://run.googleapis.com/v2/{_JOB}:run",
            {"overrides": {"containerOverrides": [{"args": args}]}},
        )
    ]


def test_an_answer_without_an_execution_names_the_operation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _post(url: str, **kwargs: Any) -> httpx.Response:
        body = {"name": "projects/p/locations/r/operations/op-1"}
        return httpx.Response(200, json=body, request=httpx.Request("POST", url))

    monkeypatch.setattr(httpx, "post", _post)
    assert start_corral(_JOB, ["benchmark"]) == "op-1"


@pytest.mark.parametrize("content", [b"", b"not json", b"[]"])
def test_an_accepted_start_with_an_unreadable_answer_is_still_started(
    monkeypatch: pytest.MonkeyPatch, content: bytes
) -> None:
    def _post(url: str, **kwargs: Any) -> httpx.Response:
        return httpx.Response(200, content=content, request=httpx.Request("POST", url))

    monkeypatch.setattr(httpx, "post", _post)
    assert start_corral(_JOB, ["benchmark"]) == ""


def test_a_refused_start_raises_with_the_status(monkeypatch: pytest.MonkeyPatch) -> None:
    def _post(url: str, **kwargs: Any) -> httpx.Response:
        return httpx.Response(403, request=httpx.Request("POST", url))

    monkeypatch.setattr(httpx, "post", _post)
    with pytest.raises(CorralStartError, match="HTTP 403"):
        start_corral(_JOB, ["benchmark"])


@pytest.mark.parametrize("status,nothing_started", [(403, True), (503, True), (504, False)])
def test_only_a_clear_refusal_says_nothing_started(
    monkeypatch: pytest.MonkeyPatch, status: int, nothing_started: bool
) -> None:
    def _post(url: str, **kwargs: Any) -> httpx.Response:
        return httpx.Response(status, request=httpx.Request("POST", url))

    monkeypatch.setattr(httpx, "post", _post)
    with pytest.raises(CorralStartError) as refused:
        start_corral(_JOB, ["benchmark"])
    assert refused.value.nothing_started is nothing_started


def test_an_unreachable_cloud_run_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    def _post(url: str, **kwargs: Any) -> httpx.Response:
        raise httpx.ConnectError("down")

    monkeypatch.setattr(httpx, "post", _post)
    with pytest.raises(CorralStartError, match="could not be reached"):
        start_corral(_JOB, ["benchmark"])


def test_a_start_that_times_out_may_have_started(monkeypatch: pytest.MonkeyPatch) -> None:
    def _post(url: str, **kwargs: Any) -> httpx.Response:
        raise httpx.ReadTimeout("slow")

    monkeypatch.setattr(httpx, "post", _post)
    with pytest.raises(CorralStartError, match="may have started") as unanswered:
        start_corral(_JOB, ["benchmark"])
    assert not unanswered.value.nothing_started


def test_a_slow_sign_in_never_sends_the_start(monkeypatch: pytest.MonkeyPatch) -> None:
    clock = iter([0.0, corral_start.START_TIMEOUT_S + 1])
    monkeypatch.setattr("coval_bench.s2s.corral_start.time.monotonic", lambda: next(clock))

    def _post(url: str, **kwargs: Any) -> httpx.Response:
        raise AssertionError("a late start must not be sent")

    monkeypatch.setattr(httpx, "post", _post)
    with pytest.raises(CorralStartError, match="nothing was started"):
        start_corral(_JOB, ["benchmark"])


def test_a_failed_sign_in_starts_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    def _no_credentials(scopes: Any) -> Any:
        raise RuntimeError("no credentials")

    monkeypatch.setattr("google.auth.default", _no_credentials)
    with pytest.raises(CorralStartError, match="could not sign in"):
        start_corral(_JOB, ["benchmark"])


def _execution(name: str, args: list[str], done: bool = False) -> dict[str, Any]:
    execution: dict[str, Any] = {
        "name": f"{_JOB}/executions/{name}",
        "template": {"containers": [{"args": args}]},
    }
    if done:
        execution["completionTime"] = "2026-01-01T00:00:00Z"
    return execution


def _listing(monkeypatch: pytest.MonkeyPatch, executions: list[dict[str, Any]]) -> list[str]:
    asked: list[str] = []

    def _get(url: str, **kwargs: Any) -> httpx.Response:
        asked.append(url)
        body = {"executions": executions}
        return httpx.Response(200, json=body, request=httpx.Request("GET", url))

    monkeypatch.setattr(httpx, "get", _get)
    return asked


def test_an_unfinished_run_of_the_same_model_and_test_set_is_found(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    same = corral_args(model="acme/talk-2", test_set="desk.v1")
    asked = _listing(
        monkeypatch,
        [
            _execution("harness-done1", same, done=True),
            _execution("harness-other", corral_args(model="acme/talk-3", test_set="desk.v1")),
            _execution("harness-else1", corral_args(model="acme/talk-2", test_set="desk.v2")),
            _execution("harness-live1", same),
        ],
    )
    assert running_execution(_JOB, "acme/talk-2", "desk.v1") == "harness-live1"
    assert asked == [f"https://run.googleapis.com/v2/{_JOB}/executions"]


def test_no_unfinished_run_is_none(monkeypatch: pytest.MonkeyPatch) -> None:
    done = _execution("harness-done1", corral_args(model="acme/talk-2", test_set="desk.v1"), True)
    _listing(monkeypatch, [done, _execution("harness-bare1", []), {"name": "x"}])
    assert running_execution(_JOB, "acme/talk-2", "desk.v1") is None


def test_a_listing_that_fails_is_an_error(monkeypatch: pytest.MonkeyPatch) -> None:
    def _get(url: str, **kwargs: Any) -> httpx.Response:
        return httpx.Response(403, request=httpx.Request("GET", url))

    monkeypatch.setattr(httpx, "get", _get)
    with pytest.raises(CorralStartError, match="could not check"):
        running_execution(_JOB, "acme/talk-2", "desk.v1")


def test_the_catalog_names_models_and_is_read_once(monkeypatch: pytest.MonkeyPatch) -> None:
    reads: list[str] = []

    def _get(url: str, **kwargs: Any) -> httpx.Response:
        reads.append(url)
        body = [{"provider": "acme", "name": "talk-2"}, {"provider": "acme", "name": "talk-3"}]
        return httpx.Response(200, json=body, request=httpx.Request("GET", url))

    monkeypatch.setattr(httpx, "get", _get)
    assert catalog_models() == frozenset({"acme/talk-2", "acme/talk-3"})
    assert catalog_models() == frozenset({"acme/talk-2", "acme/talk-3"})
    assert reads == [corral_start.CATALOG_URL]


@pytest.mark.parametrize("status,body", [(500, None), (200, {"not": "a list"}), (200, [{}])])
def test_an_unreadable_catalog_is_none(
    monkeypatch: pytest.MonkeyPatch, status: int, body: Any
) -> None:
    def _get(url: str, **kwargs: Any) -> httpx.Response:
        return httpx.Response(status, json=body, request=httpx.Request("GET", url))

    monkeypatch.setattr(httpx, "get", _get)
    assert catalog_models() is None


_LISTED = {
    "s2s": [
        {"provider": "hush", "name": "quiet-1", "registry": {"architecture": "speech-to-speech"}}
    ]
}


def _public(monkeypatch: pytest.MonkeyPatch, models: frozenset[str] | None) -> None:
    monkeypatch.setattr(corral_start, "catalog_models", lambda: models)


def test_runnable_models_are_the_catalog_plus_the_private_list(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _public(monkeypatch, frozenset({"acme/talk-2"}))
    monkeypatch.setattr("coval_bench.gcs.read_json", lambda bucket, key: _LISTED)
    assert runnable_models("gs://b/list.json") == frozenset({"acme/talk-2", "hush/quiet-1"})


def test_the_two_lists_are_kept_apart(monkeypatch: pytest.MonkeyPatch) -> None:
    _public(monkeypatch, frozenset({"acme/talk-2"}))
    monkeypatch.setattr("coval_bench.gcs.read_json", lambda bucket, key: _LISTED)
    assert model_lists("gs://b/list.json") == (
        frozenset({"acme/talk-2"}),
        frozenset({"hush/quiet-1"}),
    )


def test_no_private_list_set_leaves_the_catalog(monkeypatch: pytest.MonkeyPatch) -> None:
    _public(monkeypatch, frozenset({"acme/talk-2"}))
    assert runnable_models("") == frozenset({"acme/talk-2"})


@pytest.mark.parametrize("found", [None, {"no": "list"}])
def test_an_unreadable_private_list_skips_the_check(
    monkeypatch: pytest.MonkeyPatch, found: Any
) -> None:
    _public(monkeypatch, frozenset({"acme/talk-2"}))
    monkeypatch.setattr("coval_bench.gcs.read_json", lambda bucket, key: found)
    assert runnable_models("gs://b/list.json") is None


def test_an_unreadable_catalog_skips_the_check_without_reading_the_private_list(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _public(monkeypatch, None)
    assert runnable_models("gs://b/list.json") is None


def test_an_unfinished_run_on_a_later_page_is_found(monkeypatch: pytest.MonkeyPatch) -> None:
    same = corral_args(model="acme/talk-2", test_set="desk.v1")
    pages = {
        None: {"executions": [_execution("harness-new01", [])], "nextPageToken": "p2"},
        "p2": {"executions": [_execution("harness-live1", same)]},
    }
    asked: list[Any] = []

    def _get(url: str, **kwargs: Any) -> httpx.Response:
        token = kwargs["params"].get("pageToken")
        asked.append(token)
        return httpx.Response(200, json=pages[token], request=httpx.Request("GET", url))

    monkeypatch.setattr(httpx, "get", _get)
    assert running_execution(_JOB, "acme/talk-2", "desk.v1") == "harness-live1"
    assert asked == [None, "p2"]


def test_the_listing_stops_at_a_page_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    asked: list[Any] = []

    def _get(url: str, **kwargs: Any) -> httpx.Response:
        asked.append(kwargs["params"].get("pageToken"))
        body = {"executions": [], "nextPageToken": "more"}
        return httpx.Response(200, json=body, request=httpx.Request("GET", url))

    monkeypatch.setattr(httpx, "get", _get)
    assert running_execution(_JOB, "acme/talk-2", "desk.v1") is None
    assert len(asked) == corral_start.LIST_MAX_PAGES
