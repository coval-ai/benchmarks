from __future__ import annotations

import json
from importlib import resources

import pytest

from coval_bench.datasets.suite import (
    DEDICATED_STT_SUITE,
    DEDICATED_TTS_SAMPLE_SIZE,
    DEDICATED_TTS_SUITE,
    DEFAULT_SAMPLE_SIZE,
    SHARED_TTS_SUITE,
    tts_sample_size,
)


def test_suite_sizes_fit_their_manifests() -> None:
    manifests = resources.files("coval_bench.datasets.manifests")
    for dataset_id, size in DEDICATED_STT_SUITE.items():
        items = json.loads(manifests.joinpath(f"{dataset_id}.json").read_text())["items"]
        assert size <= len(items), dataset_id


@pytest.mark.parametrize(
    ("source", "dataset_id", "override", "expected"),
    [
        ("shared", "tts-v2", None, SHARED_TTS_SUITE["tts-v2"]),
        ("shared", "tts-v1", None, DEFAULT_SAMPLE_SIZE),
        ("dedicated", "tts-v2", None, DEDICATED_TTS_SUITE["tts-v2"]),
        ("dedicated", "tts-v1", None, DEDICATED_TTS_SAMPLE_SIZE),
        ("dedicated", "tts-v2", 7, 7),
        ("shared", "tts-v2", 7, 7),
    ],
)
def test_tts_sample_size_owned_by_suite(
    source: str, dataset_id: str, override: int | None, expected: int
) -> None:
    assert tts_sample_size(source, dataset_id, override) == expected
