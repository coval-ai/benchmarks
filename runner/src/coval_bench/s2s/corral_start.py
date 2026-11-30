# Copyright 2026 The Coval Benchmarks Authors
# SPDX-License-Identifier: Apache-2.0

"""Start one S2S run on the private Corral job."""

from __future__ import annotations

from collections.abc import Sequence

import httpx
import structlog

logger = structlog.get_logger("coval_bench.s2s.corral_start")

RUN_SCOPE = "https://www.googleapis.com/auth/cloud-platform"
START_TIMEOUT_S = 10.0


class CorralStartError(Exception):
    """Cloud Run did not start the job; the message is safe to show an admin."""


def corral_args(
    *,
    model: str,
    test_set: str,
    personas: Sequence[str] | None = None,
    metrics: Sequence[str] | None = None,
    test_cases: Sequence[str] | None = None,
    prompt_from: str | None = None,
) -> list[str]:
    """Corral's arguments for one model on one test set; None means all the test set lists."""
    args = ["benchmark", "--assets", test_set, "--s2s", model]
    if prompt_from:
        args += ["--prompt-from", prompt_from]
    args += ["--personas", ",".join(personas) if personas else "all"]
    if metrics:
        args += ["--metrics", ",".join(metrics)]
    if test_cases:
        args += ["--test-cases", ",".join(test_cases)]
    return args


def start_corral(job: str, args: Sequence[str]) -> str:
    """Ask Cloud Run to start ``job`` (a full job resource name) with ``args``; the execution."""
    try:
        import google.auth
        import google.auth.transport.requests

        credentials, _ = google.auth.default(scopes=[RUN_SCOPE])
        credentials.refresh(google.auth.transport.requests.Request())  # type: ignore[no-untyped-call]
        response = httpx.post(
            f"https://run.googleapis.com/v2/{job}:run",
            headers={"Authorization": f"Bearer {credentials.token}"},
            json={"overrides": {"containerOverrides": [{"args": list(args)}]}},
            timeout=START_TIMEOUT_S,
        )
        response.raise_for_status()
    except httpx.HTTPStatusError as exc:
        logger.warning("corral_start_refused", job=job, status=exc.response.status_code)
        raise CorralStartError(
            f"Cloud Run refused to start the run (HTTP {exc.response.status_code})"
        ) from exc
    except Exception as exc:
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
