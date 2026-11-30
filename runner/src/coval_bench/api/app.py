# Copyright 2026 The Coval Benchmarks Authors
# SPDX-License-Identifier: Apache-2.0

"""FastAPI application factory for the Coval Benchmarks API.

Usage::

    from coval_bench.api.app import create_app
    app = create_app()

The factory wires the psycopg3 connection pool lifespan, CORS middleware
(ADR-015 — configured in-app, not infra), slowapi rate-limiting (ADR-013),
and all routers.
"""

from __future__ import annotations

import atexit
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import cast

import structlog
from fastapi import FastAPI
from fastapi.exception_handlers import (
    http_exception_handler,
    request_validation_exception_handler,
)
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from posthog import Posthog
from slowapi.errors import RateLimitExceeded
from slowapi.middleware import SlowAPIMiddleware
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.requests import Request
from starlette.responses import JSONResponse, Response

from coval_bench import __version__
from coval_bench.api import v3
from coval_bench.api.cache import new_cache_locks, new_response_cache
from coval_bench.api.compression import SelectiveGZipMiddleware
from coval_bench.api.internal import never_shared
from coval_bench.api.ratelimit import _rate_limit_handler, limiter
from coval_bench.api.request_logging import RequestLoggingMiddleware
from coval_bench.api.routers import (
    admin_benchmarks,
    admin_companies,
    admin_health,
    admin_models,
    admin_pricing,
    admin_runs,
    aggregates,
    arena,
    health,
    leaderboard,
    llm_proxy,
    mocktools,
    pricing,
    providers,
    results,
    results_v2,
    robots,
    runs,
    s2s_samples,
    tags,
    v3_companies,
    v3_latency,
    v3_metrics,
    v3_models,
    v3_quality,
    v3_sweeps,
)
from coval_bench.config import Settings, get_settings
from coval_bench.db.conn import lifespan_pool
from coval_bench.db.registry_store import fetch_models
from coval_bench.fixture_sources import install_fixture_providers
from coval_bench.llm.benchmark import llm_models, make_clients
from coval_bench.logging import configure_logging
from coval_bench.mocktools.dispatch import SUITES, Suite, build_suite
from coval_bench.mocktools.traces import SERVICE_NAME as TRACE_SERVICE_NAME
from coval_bench.mocktools.traces import drain as drain_mock_tool_exports
from coval_bench.mocktools.traces import new_tracer_provider
from coval_bench.telemetry import build_resource

logger = structlog.get_logger("coval_bench.api")


async def _never_shared_http_error(request: Request, exc: Exception) -> Response:
    """The stock HTTP error, marked as this caller's alone.

    FastAPI builds an exception response from scratch, so the headers a route set
    on its injected ``Response`` are gone by the time the error is rendered. An
    embargoed recording answers 404 to the public and 302 to a partner at the very
    same URL, and without this a shared cache could hand the 404 to the partner.
    """
    http_exc = cast("StarletteHTTPException", exc)
    response: Response
    if request.url.path.startswith(v3.PREFIX):
        response = JSONResponse(
            v3.http_error_body(http_exc),
            status_code=v3.http_status(http_exc),
            headers=http_exc.headers,
        )
    else:
        response = await http_exception_handler(request, http_exc)
    never_shared(response)
    return response


async def _never_shared_validation_error(request: Request, exc: Exception) -> Response:
    """A rejected request parameter, under the same cache policy as every error."""
    validation_exc = cast("RequestValidationError", exc)
    response: Response
    if request.url.path.startswith(v3.PREFIX):
        response = JSONResponse(v3.validation_error_body(validation_exc), status_code=400)
    else:
        response = await request_validation_exception_handler(request, validation_exc)
    never_shared(response)
    return response


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create and configure the FastAPI application.

    Args:
        settings: Optional pre-built Settings instance. When ``None``, calls
            ``get_settings()`` which reads from environment variables.

    Returns:
        A fully configured FastAPI app ready to be served by uvicorn.
    """
    resolved: Settings = settings if settings is not None else get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        configure_logging(level=resolved.log_level)
        logger.info("api_startup")
        posthog_client: Posthog | None = None
        if not resolved.posthog_disabled and resolved.posthog_project_token:
            try:
                posthog_client = Posthog(
                    resolved.posthog_project_token,
                    host=resolved.posthog_host,
                    enable_exception_autocapture=True,
                )
                atexit.register(posthog_client.shutdown)
            except Exception:
                logger.warning("posthog_init_failed", exc_info=True)
                posthog_client = None
        app.state.posthog = posthog_client
        llm_clients = make_clients(resolved)
        logger.info("llm_clients_ready", providers=sorted(llm_clients))
        app.state.llm_clients = llm_clients
        # Built here rather than on first request: loading and cross-checking the
        # fixtures inside a live call would put that cost on the agent's turn.
        # Absent fixtures are normal in CI and a fresh checkout, so the route
        # answers 503 rather than the service refusing to start.
        install_fixture_providers(resolved)
        suites: dict[str, Suite] = {}
        for suite in SUITES:
            try:
                suites[suite] = build_suite(suite)
            except (FileNotFoundError, NotADirectoryError, ValueError):
                logger.warning("mock_tools_suite_unusable", suite=suite, exc_info=True)
                continue
            if not suites[suite].checks:
                logger.warning("mock_tools_answers_absent", suite=suite)
        if resolved.mock_tools_suite not in suites:
            logger.warning("mock_tools_default_suite_absent", suite=resolved.mock_tools_suite)
        app.state.mock_suites = suites
        tracer_provider = new_tracer_provider(build_resource(resolved, TRACE_SERVICE_NAME))
        app.state.tracer_provider = tracer_provider
        try:
            async with lifespan_pool(resolved) as pool:
                app.state.pool = pool
                app.state.settings = resolved
                try:
                    roster = await fetch_models(pool)
                except Exception:
                    logger.warning("llm_client_check_skipped", exc_info=True)
                else:
                    for model in llm_models(roster):
                        if model.collected and model.provider not in llm_clients:
                            logger.error("llm_client_missing", provider=model.provider)
                yield
        finally:
            for llm_client in llm_clients.values():
                await llm_client.aclose()
            await drain_mock_tool_exports()
            tracer_provider.shutdown()
            if posthog_client is not None:
                try:
                    posthog_client.shutdown()  # type: ignore[no-untyped-call]
                except Exception:
                    logger.warning("posthog_shutdown_failed", exc_info=True)
                atexit.unregister(posthog_client.shutdown)
        logger.info("api_shutdown")

    app = FastAPI(
        title="Coval Benchmarks API",
        version=__version__,
        lifespan=lifespan,
        docs_url="/docs",
        openapi_url="/openapi.json",
    )

    # CORS — allowlist read from settings; never hard-coded (ADR-015).
    # Headers are explicit: the `*` wildcard never covers Authorization.
    app.add_middleware(
        CORSMiddleware,
        allow_origins=resolved.cors_origins,
        allow_origin_regex=resolved.cors_origin_regex,
        allow_credentials=False,
        allow_methods=["GET", "POST", "PATCH", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type", "If-Match"],
        max_age=600,
    )

    # /mock and /llm are excluded alongside /clips: compression would add jitter to
    # a response whose latency is either held fixed (/mock) or measured (/llm).
    app.add_middleware(
        SelectiveGZipMiddleware,
        minimum_size=1024,
        exclude_prefixes=("/clips", "/mock", "/llm"),
    )

    app.state.response_cache = new_response_cache()
    app.state.cache_locks = new_cache_locks()

    # Error responses carry the same caller-scoped cache policy as successful ones.
    app.add_exception_handler(StarletteHTTPException, _never_shared_http_error)
    app.add_exception_handler(RequestValidationError, _never_shared_validation_error)

    # Rate limiting (ADR-013) — in-memory per-instance; see ratelimit.py for caveat.
    app.state.limiter = limiter
    app.add_exception_handler(RateLimitExceeded, _rate_limit_handler)  # type: ignore[arg-type]
    app.add_middleware(SlowAPIMiddleware)

    app.add_middleware(RequestLoggingMiddleware)

    # Routers
    app.include_router(health.router)
    app.include_router(health.v1_router, prefix="/v1")
    app.include_router(robots.router)
    app.include_router(runs.router, prefix="/v1")
    app.include_router(results.router, prefix="/v1")
    app.include_router(results_v2.router, prefix="/v2")
    app.include_router(aggregates.router, prefix="/v1")
    app.include_router(leaderboard.router, prefix="/v1")
    app.include_router(providers.router, prefix="/v1")
    app.include_router(tags.router, prefix="/v1")
    app.include_router(pricing.router, prefix="/v1")
    app.include_router(s2s_samples.router, prefix="/v1")
    app.include_router(arena.router, prefix="/v1")
    app.include_router(admin_benchmarks.router, prefix="/v1")
    app.include_router(admin_companies.router, prefix="/v1")
    app.include_router(admin_health.router, prefix="/v1")
    app.include_router(admin_models.router, prefix="/v1")
    app.include_router(admin_pricing.router, prefix="/v1")
    app.include_router(admin_runs.router, prefix="/v1")
    app.include_router(v3_companies.router, prefix=v3.PREFIX)
    app.include_router(v3_latency.router, prefix=v3.MODALITY_PREFIX, responses=v3.NO_MODALITY)
    app.include_router(v3_metrics.router, prefix=v3.PREFIX)
    app.include_router(v3_models.router, prefix=v3.PREFIX)
    app.include_router(v3_quality.router, prefix=v3.MODALITY_PREFIX, responses=v3.NO_MODALITY)
    app.include_router(v3_sweeps.router, prefix=v3.MODALITY_PREFIX, responses=v3.NO_MODALITY)
    # Not under /v1 and not rate limited: an appliance the agents call, not
    # public read API. slowapi carries no default limit, so /mock and /llm are exempt
    # by construction — a 429 mid-conversation would be graded as the agent failing.
    app.include_router(mocktools.router)
    app.include_router(llm_proxy.router)

    # Serve locally-generated arena clips when no external audio host is set
    # (prod sets arena_gcs_bucket for GCS, or arena_audio_base_url for a CDN origin).
    if not resolved.arena_audio_base_url and not resolved.arena_gcs_bucket:
        clips_dir = resolved.arena_audio_dir / "clips"
        clips_dir.mkdir(parents=True, exist_ok=True)
        app.mount("/clips", StaticFiles(directory=clips_dir), name="clips")

    return app
