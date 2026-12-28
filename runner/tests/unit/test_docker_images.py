# Copyright 2026 The Coval Benchmarks Authors
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the Dockerfiles that build the runner images."""

from __future__ import annotations

import re
from pathlib import Path


def test_every_image_installs_with_the_same_uv_version() -> None:
    """Every image installs from the same uv.lock, so they share one uv."""
    dockerfiles = sorted(
        path
        for path in Path(__file__).parents[2].glob("Dockerfile*")
        if path.suffix != ".dockerignore"
    )
    versions = {
        dockerfile.name: re.findall(
            r"^FROM ghcr\.io/astral-sh/uv:(\S+)", dockerfile.read_text(), re.MULTILINE
        )
        for dockerfile in dockerfiles
    }
    assert all(len(found) == 1 for found in versions.values()), versions
    assert len({found[0] for found in versions.values()}) == 1, versions
