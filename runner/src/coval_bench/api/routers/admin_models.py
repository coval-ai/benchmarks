# Copyright 2026 The Coval Benchmarks Authors
# SPDX-License-Identifier: Apache-2.0

"""Admin registry endpoints: which models exist, their state, tags, and history.

Every route requires a coval-org Clerk session (``require_coval_admin``), and
every response is marked private: rows carry unpublished models and staff
emails, so a shared cache must never hold one. The tag vocabulary is public
and lives in ``tags.py``.

Writes enforce what the pydantic registry used to: a collected model's
provider implementation must exist for the modality (S2S is exempt; its data
is fetched, not synthesized here — and a Stopped row may outlive its
provider's code), tags must be in the vocabulary, a collected TTS model needs
a voice, and a non-empty voice pool is exactly one female and one male voice.
"""

from __future__ import annotations

import asyncio
from datetime import datetime
from typing import Any

from fastapi import APIRouter, Depends, Header, HTTPException, Response
from psycopg_pool import AsyncConnectionPool

from coval_bench.api.clerk import CovalAdmin
from coval_bench.api.deps import get_pool, get_settings, require_coval_admin
from coval_bench.api.internal import _RETIRED_BOARD_KEYS, never_shared
from coval_bench.api.schemas import (
    AdminChangeOut,
    AdminModelCreate,
    AdminModelOut,
    AdminModelPatch,
    AdminModelsResponse,
    AdminModelUpdateResponse,
    ModelPatch,
)
from coval_bench.config import Settings
from coval_bench.db.registry_store import (
    DuplicateKey,
    ModelChange,
    ModelRecord,
    NewModel,
    RegistryStore,
    StaleEdit,
)
from coval_bench.registries import Benchmark, Gender, Visibility
from coval_bench.registries.metrics import METRIC_EXCLUSIONS
from coval_bench.registries.models import Architecture, Orchestration
from coval_bench.registries.provider_keys import provider_names
from coval_bench.s2s.corral_start import model_lists
from coval_bench.s2s.sync_trigger import start_s2s_sync

router = APIRouter(tags=["admin"], dependencies=[Depends(require_coval_admin)])

# PATCH fields where null is a value, not an omission.
_NULLABLE_FIELDS = frozenset(
    {
        "voice",
        "creator",
        "region",
        "color",
        "display_name",
        "architecture",
        "orchestration",
        "price_usd",
    }
)

_SYNC_NOT_STARTED = (
    "the S2S daily runs were not updated now; the next daily sync will pick this change up"
)
_SYNC_START_TIMEOUT_S = 15.0
_LISTS_TIMEOUT_S = 15.0


def _model_out(record: ModelRecord, history: list[ModelChange]) -> AdminModelOut:
    return AdminModelOut.model_validate(
        {
            **record.model_dump(),
            "published": record.visibility == "public",
            "history": [AdminChangeOut.model_validate(change.model_dump()) for change in history],
        }
    )


def _level(published: bool) -> Visibility:
    """The level the older ``published`` flag asks for."""
    return "public" if published else "partner"


def with_switches(fields: dict[str, Any]) -> dict[str, Any]:
    """*fields* with a switch sent as null left out."""
    return {
        field: value
        for field, value in fields.items()
        if field not in ("collected", "latency", "quality") or value is not None
    }


def _implemented_providers(modality: Benchmark) -> frozenset[str] | None:
    """Provider names with code for *modality*, or ``None`` when any name is fine."""
    if modality is Benchmark.STT:
        return provider_names("stt")
    if modality is Benchmark.TTS:
        return provider_names("tts")
    return None


async def _validate_model(candidate: NewModel | ModelRecord, store: RegistryStore) -> None:
    """The write-time rules the registry's review used to enforce; 422 on violation."""
    implemented = _implemented_providers(candidate.modality)
    if candidate.collected and implemented is not None and candidate.provider not in implemented:
        raise HTTPException(
            422,
            f"no {candidate.modality} provider implementation named {candidate.provider!r}; "
            "without one a model can only exist uncollected",
        )
    vocabulary = {tag.value for tag in await store.list_tags()}
    unknown = [tag for tag in candidate.tags if tag not in vocabulary]
    if unknown:
        raise HTTPException(422, f"unknown tags: {unknown}")
    if candidate.modality is not Benchmark.TTS and candidate.voice is not None:
        raise HTTPException(422, "a synthesis voice is TTS-only")
    if (
        candidate.modality is Benchmark.TTS
        and candidate.collected
        and candidate.voice is None
        and not candidate.voices
    ):
        raise HTTPException(422, "a collected TTS model needs a voice or a voice pool")
    if candidate.modality is not Benchmark.S2S and (
        candidate.architecture is not None or candidate.orchestration is not None
    ):
        raise HTTPException(422, "architecture and orchestration are S2S-only")
    if candidate.modality is Benchmark.S2S and candidate.architecture is None:
        raise HTTPException(422, "an S2S model needs an architecture")
    if candidate.voices:
        if candidate.modality is not Benchmark.TTS:
            raise HTTPException(422, "voice pools are TTS-only")
        genders = sorted(voice.gender for voice in candidate.voices)
        if genders != [Gender.FEMALE, Gender.MALE]:
            raise HTTPException(422, "a voice pool holds exactly one female and one male voice")
        if len({voice.id for voice in candidate.voices}) != len(candidate.voices):
            raise HTTPException(422, "voice pool ids must be distinct")


def _corral_runs(model: NewModel | ModelRecord) -> bool:
    """Whether Corral runs this model itself: speech-to-speech S2S that is not a platform."""
    return (
        model.modality is Benchmark.S2S
        and model.architecture is Architecture.SPEECH_TO_SPEECH
        and model.orchestration is not Orchestration.PLATFORM
    )


async def _require_listed(candidate: NewModel | ModelRecord, settings: Settings) -> None:
    """Refuse an S2S model Corral runs unless exactly one model list names it.

    No private list set skips this.
    """
    uri = settings.listed_models_uri.strip()
    if not uri or not _corral_runs(candidate):
        return
    try:
        lists = await asyncio.wait_for(
            asyncio.to_thread(model_lists, uri), timeout=_LISTS_TIMEOUT_S
        )
    except TimeoutError:
        lists = None
    if lists is None:
        raise HTTPException(503, "the model lists are unavailable, so the name was not checked")
    public, private = lists
    name = f"{candidate.provider}/{candidate.model}"
    if name in public and name in private:
        raise HTTPException(
            422, f"{name} is in both Corral's catalog and the private model list; keep it in one"
        )
    if name not in public and name not in private:
        raise HTTPException(422, f"{name} is not in Corral's catalog or the private model list")


def _rename_warnings(before: ModelRecord, after: ModelRecord) -> list[str]:
    """Code references a rename leaves pointing at the old or new key."""
    old = (before.provider, before.model)
    new = (after.provider, after.model)
    if old == new:
        return []
    warnings = [
        f"METRIC_EXCLUSIONS[{metric}] still names {old[0]}/{old[1]}; "
        "the renamed model is no longer excluded"
        for metric, pairs in METRIC_EXCLUSIONS.items()
        if old in pairs
    ]
    for retired, current in _RETIRED_BOARD_KEYS.items():
        if current == old:
            warnings.append(
                f"the retired board key {retired[0]}/{retired[1]} maps to {old[0]}/{old[1]}, "
                "which no longer exists"
            )
        if retired == new:
            warnings.append(
                f"{new[0]}/{new[1]} is a retired board key; artefacts stored under it "
                "are treated as embargoed history"
            )
    return warnings


@router.get("/admin/models", response_model=AdminModelsResponse)
async def list_admin_models(
    response: Response,
    pool: AsyncConnectionPool[Any] = Depends(get_pool),
) -> AdminModelsResponse:
    """Every registered model with its state, tags, and recent history."""
    never_shared(response)
    store = RegistryStore(pool)
    models = await store.list_models()
    history = await store.recent_history()
    return AdminModelsResponse(
        models=[_model_out(record, history.get(record.id, [])) for record in models]
    )


@router.post("/admin/models", response_model=AdminModelOut, status_code=201)
async def create_admin_model(
    body: AdminModelCreate,
    response: Response,
    admin: CovalAdmin = Depends(require_coval_admin),
    pool: AsyncConnectionPool[Any] = Depends(get_pool),
    settings: Settings = Depends(get_settings),
) -> AdminModelOut:
    """Create a model. It starts collecting immediately; nothing is public yet."""
    never_shared(response)
    store = RegistryStore(pool)
    new = NewModel.model_validate(
        {
            **with_switches(body.model_dump(exclude_unset=True)),
            "visibility": body.visibility or _level(body.published),
        }
    )
    record = await create_model(
        new, store, settings, user_id=admin.user_id, org_id=None, email=admin.email
    )
    response.headers["ETag"] = etag(record)
    return _model_out(record, await store.history(record.id))


async def create_model(
    new: NewModel,
    store: RegistryStore,
    settings: Settings,
    *,
    org_id: str | None,
    user_id: str | None = None,
    email: str | None = None,
) -> ModelRecord:
    """Validate and insert a model, and start the S2S sync when it joins the daily runs."""
    await _validate_model(new, store)
    await _require_listed(new, settings)
    try:
        record = await store.insert_model(new, user_id=user_id, org_id=org_id, email=email)
    except DuplicateKey as exc:
        raise HTTPException(409, str(exc)) from exc
    if _changes_daily_s2s(None, record):
        await _start_sync(settings)
    return record


def _changes_daily_s2s(before: ModelRecord | None, after: ModelRecord) -> bool:
    """Whether this write changes who the S2S daily templates should run."""
    if after.modality is not Benchmark.S2S:
        return False
    if before is None:
        return after.collected
    return before.collected != after.collected


async def _start_sync(settings: Settings) -> bool:
    """Start the s2s-sync job; True when there is none to start (local and tests)."""
    job = settings.s2s_sync_job.strip()
    if not job:
        return True
    try:
        return await asyncio.wait_for(
            asyncio.to_thread(start_s2s_sync, job), timeout=_SYNC_START_TIMEOUT_S
        )
    except TimeoutError:
        return False


def etag(record: ModelRecord) -> str:
    """Quoted updated_at, via pydantic so it is byte-identical to the JSON body."""
    stamp = record.model_dump(mode="json")["updated_at"]
    return f'"{stamp}"'


@router.patch("/admin/models/{model_id}", response_model=AdminModelUpdateResponse)
async def update_admin_model(
    model_id: int,
    body: AdminModelPatch,
    response: Response,
    if_match: str | None = Header(default=None),
    admin: CovalAdmin = Depends(require_coval_admin),
    pool: AsyncConnectionPool[Any] = Depends(get_pool),
    settings: Settings = Depends(get_settings),
) -> AdminModelUpdateResponse:
    """Partially update a model; the history's ``old`` is what the editor saw."""
    never_shared(response)
    after, warnings = await update_model(
        model_id,
        body,
        if_match,
        pool,
        settings,
        user_id=admin.user_id,
        org_id=None,
        email=admin.email,
    )
    response.headers["ETag"] = etag(after)
    history = await RegistryStore(pool).history(model_id)
    return AdminModelUpdateResponse(model=_model_out(after, history), warnings=warnings)


async def update_model(
    model_id: int,
    body: ModelPatch,
    if_match: str | None,
    pool: AsyncConnectionPool[Any],
    settings: Settings,
    *,
    org_id: str | None,
    user_id: str | None = None,
    email: str | None = None,
) -> tuple[ModelRecord, list[str]]:
    """Validate and apply a partial update: the updated model and what a rename left behind."""
    if if_match is None:
        raise HTTPException(428, "If-Match is required: send the model's last-seen ETag")
    if if_match.strip() == "*":
        raise HTTPException(400, "If-Match must name the last-seen ETag, not *")
    try:
        expected = datetime.fromisoformat(if_match.strip().removeprefix("W/").strip('"'))
    except ValueError as exc:
        # An unreadable tag matches nothing, exactly like a readable stale one.
        raise HTTPException(412, "the If-Match tag matches no version of the model") from exc

    changes = body.model_dump(exclude_unset=True)
    null_forbidden = [
        field for field, value in changes.items() if value is None and field not in _NULLABLE_FIELDS
    ]
    if null_forbidden:
        raise HTTPException(422, f"fields that cannot be null: {null_forbidden}")

    store = RegistryStore(pool)
    current = await store.get_model(model_id)
    if current is None:
        raise HTTPException(404, "no such model")
    if changes.get("version", current.version + 1) != current.version + 1:
        raise HTTPException(422, f"version only moves up by one, to {current.version + 1}")
    published = changes.pop("published", None)
    if published is not None and published != (current.visibility == "public"):
        changes.setdefault("visibility", _level(published))
    changes = with_switches(changes)
    candidate = ModelRecord.model_validate({**current.model_dump(), **changes})
    await _validate_model(candidate, store)
    renamed = (candidate.provider, candidate.model) != (current.provider, current.model)
    if renamed or not _corral_runs(current):
        await _require_listed(candidate, settings)
    try:
        result = await store.update_model(
            model_id,
            changes,
            expected_updated_at=expected,
            user_id=user_id,
            org_id=org_id,
            email=email,
        )
    except StaleEdit as exc:
        raise HTTPException(
            412,
            f"the model changed at {exc.current.updated_at.isoformat()}; refetch and retry",
        ) from exc
    except DuplicateKey as exc:
        raise HTTPException(409, str(exc)) from exc
    if result is None:  # pragma: no cover — the row was read above
        raise HTTPException(404, "no such model")
    before, after = result
    warnings = _rename_warnings(before, after)
    if _changes_daily_s2s(before, after) and not await _start_sync(settings):
        warnings.append(_SYNC_NOT_STARTED)
    return after, warnings
