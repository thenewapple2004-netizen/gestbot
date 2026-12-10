"""Hand Landmarker settings, read from configs/hand_landmarker.json."""

from __future__ import annotations

import json
from dataclasses import dataclass, fields
from pathlib import Path

REPOSITORY = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG = REPOSITORY / "configs" / "hand_landmarker.json"


@dataclass(frozen=True)
class ModelSpec:
    """Which model file to use and how to recognise a correct copy."""

    name: str
    version: str
    url: str
    path: Path
    size_bytes: int
    sha256: str
    md5: str
    license: str


@dataclass(frozen=True)
class LandmarkerOptions:
    """Starting values, not tuned experimental settings."""

    running_mode: str = "IMAGE"
    delegate: str = "CPU"
    num_hands: int = 2
    min_hand_detection_confidence: float = 0.5
    min_hand_presence_confidence: float = 0.5
    min_tracking_confidence: float = 0.5

    def __post_init__(self):
        if self.running_mode not in ("IMAGE", "VIDEO"):
            raise ValueError("running_mode must be IMAGE or VIDEO (LIVE_STREAM is not implemented).")
        if self.delegate != "CPU":
            raise ValueError("Only the CPU delegate is supported by this project.")
        if not isinstance(self.num_hands, int) or self.num_hands < 1:
            raise ValueError(f"num_hands must be a positive integer, got {self.num_hands!r}")
        for field in fields(self):
            if field.name.startswith("min_"):
                value = getattr(self, field.name)
                if not 0.0 <= value <= 1.0:
                    raise ValueError(f"{field.name} must be between 0 and 1, got {value!r}")


def load_config(path: Path = DEFAULT_CONFIG) -> tuple[ModelSpec, LandmarkerOptions]:
    """Load settings. A relative model path is relative to the repository root."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    model = dict(data["model"])
    model["path"] = REPOSITORY / model["path"]  # an absolute path stays absolute
    return ModelSpec(**model), LandmarkerOptions(**data["options"])
