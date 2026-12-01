# Copyright 2026 The Coval Benchmarks Authors
# SPDX-License-Identifier: Apache-2.0

"""FastAPI dependency functions for the Coval Benchmarks API.

Routers import these helpers via ``Depends(get_pool)`` and
``Depends(get_settings)``. Both read from ``request.app.state``, which is
populated during the FastAPI lifespan (see ``app.py``).
"""

from __future__ import annotations

import asyncio
import hmac
from collections import defaultdict
from typing import Any, cast

import structlog
from cachetools import TTLCache
from fastapi import Depends, Header, HTTPException
from posthog import Posthog
from psycopg_pool import AsyncConnectionPool
from pydantic import SecretStr
from starlette.requests import Request

from coval_bench.api import clerk, google_auth
from coval_bench.config import Settings
from coval_bench.db.registry_store import (
    MetricShares,
    RegistryStore,
    TagRecord,
    fetch_models_and_metric_levels,
)
from coval_bench.llm.benchmark import ProxiedModel, llm_models
from coval_bench.llm.turn import TurnClient
from coval_bench.registries import RegisteredModel

logger = structlog.get_logger("coval_bench.api")


async def get_pool(request: Request) -> AsyncConnectionPool[Any]:
    """Return the async connection pool from app state.

    Raises 503 if the pool was never initialised (e.g. during startup).
    """
    pool: AsyncConnectionPool[Any] | None = request.app.state.pool
    if pool is None:
        raise HTTPException(503, "database pool not initialised")
    return pool


def get_settings(request: Request) -> Settings:
    """Return the Settings instance from app state."""
    settings: Settings = request.app.state.settings
    return settings


def bearer_token(authorization: str | None) -> str | None:
    """The token behind a Bearer authorization header, or ``None``."""
    if not authorization:
        return None
    scheme, _, token = authorization.partition(" ")
    token = token.strip()
    if scheme.lower() != "bearer" or not token:
        return None
    return token


def secret_matches(provided: str | None, expected: SecretStr | None) -> bool:
    """Constant-time match; an unset or empty secret never matches anything."""
    if provided is None or expected is None:
        return False
    value = expected.get_secret_value()
    return bool(value) and hmac.compare_digest(provided.encode(), value.encode())


def require_coval_admin(
    authorization: str | None = Header(default=None),
    settings: Settings = Depends(get_settings),
) -> clerk.CovalAdmin:
    """The verified coval caller: 401 without a proven token, 403 when it is not staff."""
    token = bearer_token(authorization)
    if token is not None and google_auth.looks_like_google(token):
        return _google_admin(token, settings)
    claims = clerk.bearer_claims(authorization, settings)
    if claims is None:
        raise _unproven("a valid Clerk session or Google identity token is required")
    user_id = claims.get("sub")
    if not isinstance(user_id, str) or not user_id:
        raise _unproven("the session token names no subject")
    org_id = claims.get("org_id")
    if (
        not isinstance(org_id, str)
        or not settings.clerk_coval_org
        or org_id != settings.clerk_coval_org
    ):
        raise HTTPException(403, "the coval org must be active on the token")
    email = claims.get("email")
    return clerk.CovalAdmin(
        user_id=user_id,
        email=email if isinstance(email, str) and email else None,
    )


def _google_admin(token: str, settings: Settings) -> clerk.CovalAdmin:
    identity = google_auth.verify(token, settings)
    if identity is None:
        raise _unproven("the Google identity token could not be verified")
    allowed = {email.lower() for email in settings.admin_google_emails}
    if identity.email not in allowed:
        raise HTTPException(403, "this Google account is not an admin")
    return clerk.CovalAdmin(user_id=identity.sub, email=identity.email)


def _unproven(detail: str) -> HTTPException:
    return HTTPException(401, detail, headers={"WWW-Authenticate": "Bearer"})


def get_posthog(request: Request) -> Posthog | None:
    """Return the PostHog client from app state, or None if analytics is disabled."""
    return cast("Posthog | None", request.app.state.posthog)


def get_cache(request: Request) -> TTLCache[Any, Any]:
    """Return the per-app response TTL cache from app state."""
    return cast("TTLCache[Any, Any]", request.app.state.response_cache)


Registry = tuple[list[tuple[int, RegisteredModel]], dict[str, str] | None, MetricShares]


async def read_registry(
    pool: AsyncConnectionPool[Any] = Depends(get_pool),
) -> Registry:
    """The model roster and metric visibility levels, read fresh on one connection per request.

    Deliberately uncached. They decide who may see an embargoed model or a hidden
    metric, and a cached copy is per-instance: unpublishing one would stay visible
    on every other instance until its copy aged out. The read is a few
    milliseconds against tables of this size.

    Raises 503 rather than falling back to a default: a made-up roster could
    serve an embargoed model to the public.
    """
    try:
        return await fetch_models_and_metric_levels(pool)
    except Exception as exc:
        logger.error("model_roster_unavailable", exc_info=True)
        raise HTTPException(503, "the model registry is unavailable") from exc


async def get_models(
    registry: Registry = Depends(read_registry),
) -> list[RegisteredModel]:
    """The model roster."""
    return [model for _, model in registry[0]]


async def get_models_by_id(
    registry: Registry = Depends(read_registry),
) -> dict[int, RegisteredModel]:
    """The model roster, by row id."""
    return dict(registry[0])


async def get_metric_visibility(
    registry: Registry = Depends(read_registry),
) -> dict[str, str]:
    """Each metric's visibility level.

    Raises 503 rather than guessing: a made-up level could serve a hidden metric.
    """
    if registry[1] is None:
        logger.error("metric_visibility_unavailable")
        raise HTTPException(503, "metric visibility is unavailable")
    return registry[1]


async def get_metric_shares(registry: Registry = Depends(read_registry)) -> MetricShares:
    """The companies each partner-level metric is shared with; a metric left out goes to all."""
    return registry[2]


async def get_proxied_model(
    provider: str,
    request: Request,
    models: list[RegisteredModel] = Depends(get_models),
) -> ProxiedModel:
    """The collected LLM model behind a /llm/{provider} route, or fail closed."""
    registered = next(
        (m for m in llm_models(models) if m.provider == provider and m.collected), None
    )
    if registered is None:
        raise HTTPException(404, f"{provider} is not a collected LLM benchmark model")
    clients: dict[str, TurnClient] = getattr(request.app.state, "llm_clients", {})
    client = clients.get(provider)
    if client is None:
        raise HTTPException(503, f"{provider} proxy is not configured")
    return ProxiedModel(provider=provider, model=registered.model, client=client)


async def get_tag_vocabulary(
    pool: AsyncConnectionPool[Any] = Depends(get_pool),
) -> dict[str, TagRecord]:
    """The FEATURES vocabulary by value, read fresh on every request like the roster."""
    try:
        return {record.value: record for record in await RegistryStore(pool).list_tags()}
    except Exception as exc:
        logger.error("tag_vocabulary_unavailable", exc_info=True)
        raise HTTPException(503, "the tag vocabulary is unavailable") from exc


def get_cache_locks(request: Request) -> defaultdict[Any, asyncio.Lock]:
    """Return the per-app cache-key locks from app state."""
    return cast("defaultdict[Any, asyncio.Lock]", request.app.state.cache_locks)


def capture_api_event(client: Posthog | None, event: str, properties: dict[str, Any]) -> None:
    """Best-effort PostHog capture for API routes; never fails the request."""
    if client is None:
        return
    try:
        client.capture(
            event, distinct_id="coval-bench-api", properties=properties, disable_geoip=True
        )
    except Exception:
        logger.warning("posthog_capture_failed", event_name=event, exc_info=True)
