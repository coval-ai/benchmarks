# Copyright 2026 The Coval Benchmarks Authors
# SPDX-License-Identifier: Apache-2.0

"""Provider-org early access via Clerk session tokens (JWKS stubbed).

The roster is four models: one public, two embargoed from the same provider,
one embargoed from another. Every expectation is written out against them.
"""

from __future__ import annotations

import json
import time
from types import SimpleNamespace
from typing import Any

import jwt
import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi import Response

from coval_bench.api import clerk
from coval_bench.api.internal import EA_STATUS_HEADER, embargoed_pairs, hidden_early_access
from coval_bench.config import Settings
from coval_bench.registries import Benchmark, RegisteredModel

_ISSUER = "https://clerk.example.com"
_PARTY = "https://benchmarks.example.com"

_PRIVATE_KEY = rsa.generate_private_key(public_exponent=65537, key_size=2048)
_OTHER_KEY = rsa.generate_private_key(public_exponent=65537, key_size=2048)
_PUBLIC_PEM = _PRIVATE_KEY.public_key().public_bytes(
    encoding=serialization.Encoding.PEM,
    format=serialization.PublicFormat.SubjectPublicKeyInfo,
)

_COVAL_ORG = "org_2coval"
_ORG_ID = "org_2abc123"


def _model(benchmark: Benchmark, provider: str, model: str, *, published: bool) -> RegisteredModel:
    return RegisteredModel(
        benchmark=benchmark,
        provider=provider,
        model=model,
        latency=True,
        quality=True,
        visibility="public" if published else "partner",
    )


_MODELS = [
    _model(Benchmark.STT, "deepgram", "nova-3", published=True),
    _model(Benchmark.S2S, "xai", "grok-voice-think-fast-1.0", published=False),
    _model(Benchmark.S2S, "xai", "grok-voice-think-fast-2.0", published=False),
    _model(Benchmark.S2S, "acme", "alpha", published=False),
]

PUBLIC = ("deepgram", "nova-3")
XAI_1 = ("xai", "grok-voice-think-fast-1.0")
XAI_2 = ("xai", "grok-voice-think-fast-2.0")
UNMAPPED = ("acme", "alpha")
# The board key grok-voice-think-fast-1.0 was published under before its rename.
# Artefacts stored under it stay embargoed alongside the current key.
XAI_RETIRED = ("xai", "grok-realtime")
# The codename gpt-live-1 was published under on the industry boards before launch.
OPENAI_RETIRED = ("openai", "violet")
RETIRED = frozenset({XAI_RETIRED, OPENAI_RETIRED})

EMBARGOED = frozenset({XAI_1, XAI_2, UNMAPPED}) | RETIRED


@pytest.fixture(autouse=True)
def _stub_jwks(monkeypatch: pytest.MonkeyPatch) -> None:
    signing_key = SimpleNamespace(key=_PUBLIC_PEM)
    client = SimpleNamespace(get_signing_key_from_jwt=lambda token: signing_key)
    monkeypatch.setattr(clerk, "_jwks", lambda issuer: client)


def _settings(
    monkeypatch: pytest.MonkeyPatch,
    issuer: str | None = _ISSUER,
    parties: str | None = f'["{_PARTY}"]',
    org_providers: str | None = None,
    coval_org: str | None = _COVAL_ORG,
) -> Settings:
    monkeypatch.setenv("DATABASE_URL", "postgresql://runner:password@localhost:5432/benchmarks")
    monkeypatch.setenv("DATASET_BUCKET", "test-bucket")
    monkeypatch.setenv("DATASET_ID", "stt-v1")
    if org_providers is None:
        monkeypatch.delenv("CLERK_ORG_PROVIDERS", raising=False)
    else:
        monkeypatch.setenv("CLERK_ORG_PROVIDERS", org_providers)
    if coval_org is None:
        monkeypatch.delenv("CLERK_COVAL_ORG", raising=False)
    else:
        monkeypatch.setenv("CLERK_COVAL_ORG", coval_org)
    if issuer is None:
        monkeypatch.delenv("CLERK_ISSUER", raising=False)
    else:
        monkeypatch.setenv("CLERK_ISSUER", issuer)
    if parties is None:
        monkeypatch.delenv("CLERK_AUTHORIZED_PARTIES", raising=False)
    else:
        monkeypatch.setenv("CLERK_AUTHORIZED_PARTIES", parties)
    return Settings()


def _mint(claims: dict[str, Any], key: rsa.RSAPrivateKey = _PRIVATE_KEY, **overrides: Any) -> str:
    now = int(time.time())
    payload: dict[str, Any] = {"iss": _ISSUER, "iat": now, "exp": now + 60, "azp": _PARTY}
    payload.update(claims)
    payload.update(overrides)
    return jwt.encode(payload, key, algorithm="RS256")


def _resolve(
    settings: Settings, authorization: str | None
) -> tuple[frozenset[tuple[str, str]], str]:
    """This caller's hidden set and the status header it got."""
    response = Response()
    hidden = hidden_early_access(
        response=response,
        authorization=authorization,
        settings=settings,
        models=_MODELS,
    )
    return hidden, response.headers[EA_STATUS_HEADER]


def test_a_coval_level_model_and_its_old_name_stay_hidden_from_a_granted_org(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    internal = RegisteredModel(
        benchmark=Benchmark.S2S,
        provider=XAI_1[0],
        model=XAI_1[1],
        latency=True,
        quality=True,
        visibility="coval",
    )
    models = [internal if (m.provider, m.model) == XAI_1 else m for m in _MODELS]
    monkeypatch.setattr("tests.api.test_clerk_scope._MODELS", models)
    partner = f"Bearer {_mint({'org_id': _ORG_ID})}"

    granted, _ = _resolve(
        _settings(monkeypatch, org_providers=json.dumps({_ORG_ID: "xai"})), partner
    )
    staff, _ = _resolve(_settings(monkeypatch), f"Bearer {_mint({'org_id': _COVAL_ORG})}")

    assert granted == {UNMAPPED, OPENAI_RETIRED, XAI_1, XAI_RETIRED}
    assert staff == frozenset()


def test_a_retired_model_and_its_old_name_stay_hidden_even_from_staff(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    retired = RegisteredModel(
        benchmark=Benchmark.S2S,
        provider=XAI_1[0],
        model=XAI_1[1],
        collected=False,
        latency=True,
        quality=True,
        visibility="partner",
    )
    models = [retired if (m.provider, m.model) == XAI_1 else m for m in _MODELS]
    monkeypatch.setattr("tests.api.test_clerk_scope._MODELS", models)
    partner = f"Bearer {_mint({'org_id': _ORG_ID})}"

    granted, _ = _resolve(
        _settings(monkeypatch, org_providers=json.dumps({_ORG_ID: "xai"})), partner
    )
    staff, _ = _resolve(_settings(monkeypatch), f"Bearer {_mint({'org_id': _COVAL_ORG})}")

    assert granted == {UNMAPPED, OPENAI_RETIRED, XAI_1, XAI_RETIRED}
    assert staff == {XAI_1, XAI_RETIRED}


def test_org_sees_its_own_providers_models_and_no_others(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _settings(monkeypatch, org_providers=json.dumps({_ORG_ID: "xai"}))
    token = _mint({"org_id": _ORG_ID})
    hidden, status = _resolve(settings, f"Bearer {token}")
    assert status == "accepted"
    assert hidden == {UNMAPPED, OPENAI_RETIRED}


def test_org_entry_can_name_one_model(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = _settings(
        monkeypatch, org_providers=json.dumps({_ORG_ID: ["xai/grok-voice-think-fast-2.0"]})
    )
    token = _mint({"org_id": _ORG_ID})
    hidden, status = _resolve(settings, f"Bearer {token}")
    assert status == "accepted"
    assert hidden == {XAI_1, XAI_RETIRED, UNMAPPED, OPENAI_RETIRED}


def test_org_entry_list_of_one_provider_unlocks_all_its_models(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _settings(monkeypatch, org_providers=json.dumps({_ORG_ID: ["xai"]}))
    token = _mint({"org_id": _ORG_ID})
    hidden, _ = _resolve(settings, f"Bearer {token}")
    assert hidden == {UNMAPPED, OPENAI_RETIRED}


def test_mapped_org_naming_nothing_unlocks_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = _settings(monkeypatch, org_providers=json.dumps({_ORG_ID: []}))
    token = _mint({"org_id": _ORG_ID})
    hidden, status = _resolve(settings, f"Bearer {token}")
    assert status == "accepted"
    assert hidden == EMBARGOED


def test_caller_level_is_partner_only_for_an_org_that_names_something(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    token = f"Bearer {_mint({'org_id': _ORG_ID})}"
    named = _settings(monkeypatch, org_providers=json.dumps({_ORG_ID: ["lab"]}))
    assert clerk.caller_level(token, named) == "partner"
    empty = _settings(monkeypatch, org_providers=json.dumps({_ORG_ID: []}))
    assert clerk.caller_level(token, empty) == "public"
    assert clerk.caller_level(None, named) == "public"


def test_caller_level_keeps_an_empty_mapping_public_even_for_the_coval_org(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    token = f"Bearer {_mint({'org_id': _ORG_ID})}"
    staff = _settings(monkeypatch, coval_org=_ORG_ID)
    assert clerk.caller_level(token, staff) == "coval"
    mapped_empty = _settings(
        monkeypatch, coval_org=_ORG_ID, org_providers=json.dumps({_ORG_ID: []})
    )
    assert clerk.caller_level(token, mapped_empty) == "public"


def test_malformed_org_entry_is_dropped(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = _settings(monkeypatch, org_providers=json.dumps({_ORG_ID: ["xai", 7]}))
    token = _mint({"org_id": _ORG_ID, "email": "partner@example.com"})
    hidden, _ = _resolve(settings, f"Bearer {token}")
    assert hidden == EMBARGOED


def test_coval_org_sees_everything(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = _settings(monkeypatch)
    token = _mint({"org_id": _COVAL_ORG})
    hidden, status = _resolve(settings, f"Bearer {token}")
    assert status == "accepted"
    assert hidden == frozenset()


def test_unset_coval_org_grants_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = _settings(monkeypatch, coval_org=None)
    token = _mint({"org_id": _COVAL_ORG})
    hidden, status = _resolve(settings, f"Bearer {token}")
    assert status == "accepted"
    assert hidden == EMBARGOED


def test_a_mapped_coval_org_gets_only_its_entry(monkeypatch: pytest.MonkeyPatch) -> None:
    """Mapping the coval org in clerk_org_providers narrows it like any other org."""
    settings = _settings(monkeypatch, org_providers=json.dumps({_COVAL_ORG: "xai"}))
    token = _mint({"org_id": _COVAL_ORG})
    hidden, status = _resolve(settings, f"Bearer {token}")
    assert status == "accepted"
    assert hidden == {UNMAPPED, OPENAI_RETIRED}


def test_a_coval_email_alone_unlocks_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    """Staff identity is the coval org, not the mailbox domain."""
    settings = _settings(monkeypatch)
    token = _mint({"email": "someone@coval.dev"})
    hidden, status = _resolve(settings, f"Bearer {token}")
    assert status == "accepted"
    assert hidden == EMBARGOED


def test_a_coval_email_in_another_org_unlocks_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The staff view requires the coval org active, whatever the email says."""
    settings = _settings(monkeypatch, org_providers=json.dumps({_ORG_ID: "xai"}))
    token = _mint({"email": "someone@coval.dev", "org_id": "org_2someoneelse"})
    hidden, status = _resolve(settings, f"Bearer {token}")
    assert status == "accepted"
    assert hidden == EMBARGOED


def test_a_lookalike_org_id_unlocks_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    """Only the exact coval org id is staff, not a superstring of it."""
    settings = _settings(monkeypatch)
    token = _mint({"org_id": f"{_COVAL_ORG}x"})
    hidden, status = _resolve(settings, f"Bearer {token}")
    assert status == "accepted"
    assert hidden == EMBARGOED


def test_session_without_the_claims_keeps_the_public_view(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _settings(monkeypatch)
    token = _mint({})
    hidden, status = _resolve(settings, f"Bearer {token}")
    assert status == "accepted"
    assert hidden == EMBARGOED


def test_signed_in_user_without_an_org_keeps_the_public_view(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _settings(monkeypatch)
    token = _mint({"email": "user@example.com", "org_id": None})
    hidden, status = _resolve(settings, f"Bearer {token}")
    assert status == "accepted"
    assert hidden == EMBARGOED


def test_unmapped_org_keeps_the_public_view(monkeypatch: pytest.MonkeyPatch) -> None:
    """A real org unlocks nothing until settings say which provider it is."""
    settings = _settings(monkeypatch, org_providers=json.dumps({_ORG_ID: "xai"}))
    token = _mint({"org_id": "org_2someoneelse"})
    hidden, status = _resolve(settings, f"Bearer {token}")
    assert status == "accepted"
    assert hidden == EMBARGOED


def test_org_without_a_configured_map_keeps_the_public_view(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _settings(monkeypatch)
    token = _mint({"org_id": _ORG_ID})
    hidden, status = _resolve(settings, f"Bearer {token}")
    assert status == "accepted"
    assert hidden == EMBARGOED


def test_claims_of_the_wrong_shape_unlock_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = _settings(monkeypatch, org_providers=json.dumps({_ORG_ID: "xai"}))
    token = _mint({"org_id": [_COVAL_ORG]})
    hidden, status = _resolve(settings, f"Bearer {token}")
    assert status == "accepted"
    assert hidden == EMBARGOED


def test_expired_token_keeps_the_public_view(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = _settings(monkeypatch)
    now = int(time.time())
    token = _mint({"org_id": _COVAL_ORG}, iat=now - 120, exp=now - 60)
    hidden, status = _resolve(settings, f"Bearer {token}")
    assert status == "unknown"
    assert hidden == EMBARGOED


def test_token_signed_by_another_key_keeps_the_public_view(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _settings(monkeypatch)
    token = _mint({"org_id": _COVAL_ORG}, key=_OTHER_KEY)
    hidden, status = _resolve(settings, f"Bearer {token}")
    assert status == "unknown"
    assert hidden == EMBARGOED


def test_token_from_another_issuer_keeps_the_public_view(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _settings(monkeypatch)
    token = _mint({"org_id": _COVAL_ORG}, iss="https://not-clerk.example.com")
    hidden, status = _resolve(settings, f"Bearer {token}")
    assert status == "unknown"
    assert hidden == EMBARGOED


def test_azp_outside_the_allowlist_keeps_the_public_view(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _settings(monkeypatch, parties=f'["{_PARTY}"]')
    token = _mint({"org_id": _COVAL_ORG}, azp="https://elsewhere.example.com")
    hidden, status = _resolve(settings, f"Bearer {token}")
    assert status == "unknown"
    assert hidden == EMBARGOED


def test_azp_in_the_allowlist_is_accepted(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = _settings(monkeypatch, parties=f'["{_PARTY}"]')
    token = _mint({"org_id": _COVAL_ORG})
    hidden, status = _resolve(settings, f"Bearer {token}")
    assert status == "accepted"
    assert hidden == frozenset()


def test_unset_authorized_parties_rejects_every_token(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = _settings(monkeypatch, parties=None)
    token = _mint({"org_id": _COVAL_ORG})
    hidden, status = _resolve(settings, f"Bearer {token}")
    assert status == "unknown"
    assert hidden == EMBARGOED


def _headers(settings: Settings, authorization: str) -> dict[str, str]:
    response = Response()
    hidden_early_access(
        response=response,
        authorization=authorization,
        settings=settings,
        models=_MODELS,
    )
    return dict(response.headers)


def test_accepted_bearer_response_is_never_stored_shared(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _settings(monkeypatch)
    token = _mint({"org_id": _COVAL_ORG})
    headers = _headers(settings, f"Bearer {token}")
    assert headers["cache-control"] == "private, no-store"


def test_bearer_responses_vary_on_authorization(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = _settings(monkeypatch)
    token = _mint({"org_id": _COVAL_ORG})
    headers = _headers(settings, f"Bearer {token}")
    assert "Authorization" in headers["vary"]


def test_bearer_is_ignored_when_clerk_is_not_configured(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _settings(monkeypatch, issuer=None)
    token = _mint({"org_id": _COVAL_ORG})
    hidden, status = _resolve(settings, f"Bearer {token}")
    assert status == "absent"
    assert hidden == EMBARGOED


def test_non_bearer_authorization_keeps_the_public_view(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _settings(monkeypatch)
    hidden, status = _resolve(settings, "Basic dXNlcjpwYXNz")
    assert status == "unknown"
    assert hidden == EMBARGOED


def test_retired_board_keys_stay_embargoed() -> None:
    """A renamed embargoed model keeps hiding artefacts stored under its old key.

    Sample manifests and result rows written before the rename still carry the
    old string, and the embargo matches on what is stored, so losing the old
    key would publish every recording and row published under that name. The
    retired key is embargoed even when no roster entry carries it.
    """
    assert embargoed_pairs([]) == RETIRED
    assert embargoed_pairs(_MODELS) == EMBARGOED


def test_org_grant_for_a_renamed_model_also_sees_its_history(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Clearing an org for a model clears it for its pre-rename artefacts.

    A grant names models, not the strings they were once published under, so an
    org cleared for the current key must still reach the manifests that name the
    old one. Otherwise a rename silently narrows what that org can see.
    """
    settings = _settings(
        monkeypatch,
        org_providers=json.dumps({_ORG_ID: ["xai/grok-voice-think-fast-1.0"]}),
    )
    token = _mint({"org_id": _ORG_ID})
    hidden, _ = _resolve(settings, f"Bearer {token}")
    assert hidden == {XAI_2, UNMAPPED, OPENAI_RETIRED}
