# Copyright 2026 The Coval Benchmarks Authors
# SPDX-License-Identifier: Apache-2.0

"""Which registered models a scheduled probe or sweep covers."""

from __future__ import annotations

from coval_bench.registries import RegisteredModel, Source


def _scheduled(roster: list[RegisteredModel]) -> list[RegisteredModel]:
    """The models of *roster* a scheduled run covers; the caller keeps only the ones with
    its switch on first. Published or not, they all run; only the API hides unpublished
    ones. Dedicated endpoints and Guava's models are left out."""
    return [
        entry
        for entry in roster
        if entry.source is not Source.DEDICATED_INFERENCE and entry.provider != "guava"
    ]
