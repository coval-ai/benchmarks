from __future__ import annotations

from typing import Final

DEFAULT_STT_DATASET: Final = "stt-v3"

SWEEP_STT_DATASETS: Final = (
    "stt-v3",
    "stt-wildasr-clean",
    "stt-wildasr-clipping",
    "stt-wildasr-farfield",
    "stt-wildasr-noisegap",
    "stt-wildasr-phonecodec",
    "stt-wildasr-accent",
)

SWEEP_TTS_DATASETS: Final = ("tts-v2",)
