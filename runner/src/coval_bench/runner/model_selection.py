# Copyright 2026 The Coval Benchmarks Authors
# SPDX-License-Identifier: Apache-2.0

"""Which registered models a probe or sweep run covers."""

from __future__ import annotations

from typing import Literal

from coval_bench.registries import RegisteredModel, Source


def _runs_daily(entry: RegisteredModel) -> bool:
    """Dedicated endpoints run daily; so do Guava's shared ones, at Guava's request."""
    return entry.source is Source.DEDICATED_INFERENCE or entry.provider == "guava"


def _select_models(
    stt_matrix: list[RegisteredModel],
    tts_matrix: list[RegisteredModel],
    *,
    source: Literal["shared", "dedicated"],
    benchmark_kind: Literal["stt", "tts", "both"],
    only: frozenset[str] | None,
) -> tuple[list[RegisteredModel], list[RegisteredModel]]:
    """The collected models this run owns. Published or not, they all run; only the
    API hides unpublished ones."""
    dedicated = source == "dedicated"
    enabled_stt = [e for e in stt_matrix if e.collected and _runs_daily(e) == dedicated]
    enabled_tts = [e for e in tts_matrix if e.collected and _runs_daily(e) == dedicated]
    if not only:
        return enabled_stt, enabled_tts
    enabled_stt = [e for e in enabled_stt if f"{e.provider}/{e.model}" in only]
    enabled_tts = [e for e in enabled_tts if f"{e.provider}/{e.model}" in only]
    in_run = (enabled_stt if benchmark_kind in ("stt", "both") else []) + (
        enabled_tts if benchmark_kind in ("tts", "both") else []
    )
    missing = only - {f"{e.provider}/{e.model}" for e in in_run}
    if missing:
        raise ValueError(
            f"--only matched no model collected for a {source} {benchmark_kind} run: "
            f"{sorted(missing)}"
        )
    return enabled_stt, enabled_tts
