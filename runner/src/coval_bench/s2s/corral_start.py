# Copyright 2026 The Coval Benchmarks Authors
# SPDX-License-Identifier: Apache-2.0

"""Start one S2S run on the private Corral job, and see what it is already running."""

from __future__ import annotations

import time
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Any

import httpx
import structlog
from google.api_core.exceptions import GoogleAPIError
from google.auth.exceptions import GoogleAuthError

from coval_bench.listed_models import read_listed_models

logger = structlog.get_logger("coval_bench.s2s.corral_start")

RUN_SCOPE = "https://www.googleapis.com/auth/cloud-platform"
START_TIMEOUT_S = 10.0
LIST_TIMEOUT_S = 10.0
LIST_MAX_PAGES = 10
CATALOG_URL = "https://raw.githubusercontent.com/coval-ai/corral/main/src/corral/models/s2s.json"
CATALOG_TIMEOUT_S = 5.0
CATALOG_TTL_S = 600.0

_catalog: dict[str, tuple[float, frozenset[str]]] = {}


class CorralStartError(Exception):
    """Cloud Run did not start the job; the message is safe to show an admin.

    ``nothing_started`` is true only when the run cannot have started.
    """

    def __init__(self, message: str, *, nothing_started: bool = False) -> None:
        super().__init__(message)
        self.nothing_started = nothing_started


def corral_args(
    *,
    model: str,
    test_set: str,
    personas: Sequence[str] | None = None,
    metrics: Sequence[str] | None = None,
    prompt_from: str | None = None,
    sample: int | None = None,
) -> list[str]:
    """Corral's arguments for one model on one test set; None means all the test set lists.

    ``sample`` is how many test cases to run; None runs them all.
    """
    args = ["benchmark", "--assets", test_set, "--s2s", model]
    if prompt_from:
        args += ["--prompt-from", prompt_from]
    args += ["--personas", ",".join(personas) if personas else "all"]
    if metrics:
        args += ["--metrics", ",".join(metrics)]
    if sample:
        args += ["--sample", str(sample)]
    return args


def _token() -> str:
    import google.auth
    import google.auth.transport.requests

    credentials, _ = google.auth.default(scopes=[RUN_SCOPE])
    credentials.refresh(google.auth.transport.requests.Request())
    return str(credentials.token)


def start_corral(job: str, args: Sequence[str]) -> str:
    """Ask Cloud Run to start ``job`` (a full job resource name) with ``args``; the execution.

    Signing in and the start share one deadline, so a slow sign-in never sends a late start.
    """
    deadline = time.monotonic() + START_TIMEOUT_S
    try:
        token = _token()
    except Exception as exc:
        logger.warning("corral_start_failed", job=job, error=type(exc).__name__)
        raise CorralStartError(
            "could not sign in to Cloud Run; nothing was started", nothing_started=True
        ) from exc
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        logger.warning("corral_start_failed", job=job, error="SignInTooSlow")
        raise CorralStartError(
            "signing in to Cloud Run took too long; nothing was started", nothing_started=True
        )
    try:
        response = httpx.post(
            f"https://run.googleapis.com/v2/{job}:run",
            headers={"Authorization": f"Bearer {token}"},
            json={"overrides": {"containerOverrides": [{"args": list(args)}]}},
            timeout=remaining,
        )
        response.raise_for_status()
    except httpx.HTTPStatusError as exc:
        logger.warning("corral_start_refused", job=job, status=exc.response.status_code)
        status = exc.response.status_code
        raise CorralStartError(
            f"Cloud Run refused to start the run (HTTP {status})",
            nothing_started=status < 500 or status == 503,
        ) from exc
    except httpx.TimeoutException as exc:
        logger.warning("corral_start_failed", job=job, error=type(exc).__name__)
        raise CorralStartError(
            "Cloud Run did not answer in time; the run may have started"
        ) from exc
    except httpx.HTTPError as exc:
        logger.warning("corral_start_failed", job=job, error=type(exc).__name__)
        raise CorralStartError("Cloud Run could not be reached to start the run") from exc
    execution = _started(response)
    logger.info("corral_started", job=job, execution=execution)
    return execution


def _started(response: httpx.Response) -> str:
    """The execution's name from an accepted start, else the operation's, else empty."""
    try:
        operation = response.json()
    except ValueError:
        return ""
    if not isinstance(operation, dict):
        return ""
    metadata = operation.get("metadata")
    name = (metadata.get("name") if isinstance(metadata, dict) else None) or operation.get("name")
    return str(name).rsplit("/", 1)[-1] if name else ""


def _flag_value(args: Sequence[object], flag: str) -> object:
    return args[args.index(flag) + 1] if flag in args[:-1] else None


@dataclass(frozen=True)
class Execution:
    """One execution of the Corral job, as Cloud Run lists it."""

    name: str
    args: tuple[object, ...]
    created: str
    finished: bool


def executions(job: str) -> Iterator[Execution]:
    """Every execution of ``job`` Cloud Run lists, read a page at a time as it is asked for."""
    try:
        headers = {"Authorization": f"Bearer {_token()}"}
        params: dict[str, str | int] = {"pageSize": 100}
        for _ in range(LIST_MAX_PAGES):
            response = httpx.get(
                f"https://run.googleapis.com/v2/{job}/executions",
                headers=headers,
                params=params,
                timeout=LIST_TIMEOUT_S,
            )
            response.raise_for_status()
            listing: Any = response.json()
            for execution in listing.get("executions", []):
                containers = (execution.get("template") or {}).get("containers") or [{}]
                yield Execution(
                    name=str(execution.get("name", "")).rsplit("/", 1)[-1],
                    args=tuple(containers[0].get("args") or []),
                    created=str(execution.get("createTime") or ""),
                    finished=bool(execution.get("completionTime")),
                )
            if not listing.get("nextPageToken"):
                break
            params["pageToken"] = listing["nextPageToken"]
    except Exception as exc:
        logger.warning("corral_running_check_failed", job=job, error=type(exc).__name__)
        raise CorralStartError("could not check whether this run is already going") from exc


def running_execution(job: str, model: str, test_set: str) -> str | None:
    """The unfinished execution of ``job`` running ``model`` on ``test_set``, if there is one."""
    for execution in executions(job):
        if (
            not execution.finished
            and _flag_value(execution.args, "--s2s") == model
            and _flag_value(execution.args, "--assets") == test_set
        ):
            return execution.name
    return None


def catalog_models() -> frozenset[str] | None:
    """The S2S models in Corral's public catalog, as provider/name; None when it can't be read."""
    cached = _catalog.get(CATALOG_URL)
    if cached and time.monotonic() - cached[0] < CATALOG_TTL_S:
        return cached[1]
    try:
        response = httpx.get(CATALOG_URL, timeout=CATALOG_TIMEOUT_S)
        response.raise_for_status()
        models = frozenset(f"{entry['provider']}/{entry['name']}" for entry in response.json())
    except Exception as exc:
        logger.warning("corral_catalog_unavailable", error=type(exc).__name__)
        return None
    _catalog[CATALOG_URL] = (time.monotonic(), models)
    return models


def model_lists(listed_models_uri: str) -> tuple[frozenset[str], frozenset[str]] | None:
    """Corral's public catalog and the private list, as provider/name; None when one can't be read.

    The private list is empty when none is set.
    """
    public = catalog_models()
    if public is None:
        return None
    if not listed_models_uri:
        return public, frozenset()
    try:
        listed, problems = read_listed_models(listed_models_uri)
    except (ValueError, RuntimeError, OSError, GoogleAPIError, GoogleAuthError) as exc:
        logger.warning("corral_private_models_unavailable", error=type(exc).__name__)
        return None
    if problems:
        logger.warning("corral_private_models_invalid", invalid=problems)
    return public, frozenset(f"{entry.provider}/{entry.name}" for entry in listed)


def runnable_models(listed_models_uri: str) -> frozenset[str] | None:
    """The S2S models Corral can run: its public catalog plus the private list, when one is set.

    None when either can't be read, so the caller skips the check.
    """
    lists = model_lists(listed_models_uri)
    return None if lists is None else lists[0] | lists[1]
