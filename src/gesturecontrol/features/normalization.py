"""Hand landmarks -> 63 numbers. Used by both dataset preprocessing and live input.

1. Pixel scale: x*W, y*H, z*W. MediaPipe normalizes x by image width and y by
   height, and documents z as scaled like x.
2. Translation: subtract the wrist (landmark 0).
3. Scale: divide by the palm size, the mean 3-D distance from the wrist to the
   four finger knuckles (landmarks 5, 9, 13, 17).

No rotation and no left/right reflection: gestures such as peace and
peace_inverted differ by orientation.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

import numpy as np

SCHEMA_VERSION = "wrist-palm-v1"
LANDMARK_NAMES = (
    "wrist", "thumb_cmc", "thumb_mcp", "thumb_ip", "thumb_tip",
    "index_mcp", "index_pip", "index_dip", "index_tip",
    "middle_mcp", "middle_pip", "middle_dip", "middle_tip",
    "ring_mcp", "ring_pip", "ring_dip", "ring_tip",
    "pinky_mcp", "pinky_pip", "pinky_dip", "pinky_tip",
)
WRIST = 0
KNUCKLES = (5, 9, 13, 17)
FEATURE_NAMES = tuple(f"{axis}{i}" for i in range(21) for axis in "xyz")
MIN_PALM_PX = 1.0  # a palm under one pixel has no usable shape


class InvalidLandmarksError(ValueError):
    pass


@dataclass(frozen=True)
class HandFeatures:
    values: np.ndarray  # float32, shape (63,)
    # Metadata, not classifier input:
    handedness: str
    handedness_score: float
    palm_size_px: float
    schema_version: str = SCHEMA_VERSION


class SchemaMismatchError(ValueError):
    pass


def _fingerprint(value: dict) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()[:16]


def feature_schema() -> dict:
    """Everything that defines what the 63 numbers mean."""
    return {
        "version": SCHEMA_VERSION, "length": len(FEATURE_NAMES), "dtype": "float32",
        "names": list(FEATURE_NAMES), "aspect_correction": "x*width, y*height, z*width",
        "origin_landmark": WRIST, "scale_landmarks": list(KNUCKLES),
        "scale": "mean 3-D distance from origin", "min_palm_px": MIN_PALM_PX,
        "rotation_normalization": False, "handedness_reflection": False,
    }


def feature_metadata(spec, options) -> dict:
    """Store this beside features and trained models. Running mode is left out on
    purpose: dataset uses IMAGE and webcam uses VIDEO."""
    extraction = {
        "model_sha256": spec.sha256, "num_hands": options.num_hands,
        "min_hand_detection_confidence": options.min_hand_detection_confidence,
        "min_hand_presence_confidence": options.min_hand_presence_confidence,
        "min_tracking_confidence": options.min_tracking_confidence,
    }
    schema = feature_schema()
    return {"schema": schema, "schema_fingerprint": _fingerprint(schema),
            "extraction": extraction, "extraction_fingerprint": _fingerprint(extraction)}


def check_compatible(stored: dict, current: dict) -> None:
    """Refuse features or a model made with a different definition."""
    for key in ("schema_fingerprint", "extraction_fingerprint"):
        if stored.get(key) != current[key]:
            raise SchemaMismatchError(f"{key} differs: stored {stored.get(key)!r}, "
                                      f"current {current[key]!r}")


def validate_features(values: np.ndarray) -> None:
    """A table (n, 63) or one row (63,) of finite float32 values."""
    if (not isinstance(values, np.ndarray) or values.dtype != np.float32
            or values.ndim not in (1, 2) or values.shape[-1] != len(FEATURE_NAMES)
            or not np.isfinite(values).all()):
        raise SchemaMismatchError("Features must be finite float32 with 63 columns")


def to_pixel_space(landmarks: np.ndarray, width: int, height: int) -> np.ndarray:
    """Validate normalized (21, 3) landmarks and give all axes the same unit."""
    for name, value in (("width", width), ("height", height)):
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value <= 0:
            raise InvalidLandmarksError(f"Image {name} must be a positive integer, got {value!r}")
    try:
        points = np.asarray(landmarks, dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise InvalidLandmarksError(f"Landmarks are not numeric: {error}") from error
    if points.shape != (21, 3):
        raise InvalidLandmarksError(f"Expected landmarks of shape (21, 3), got {points.shape}")
    if not np.isfinite(points).all():
        raise InvalidLandmarksError("Landmarks contain NaN or infinite values")
    return points * np.array([width, height, width], dtype=np.float64)


def palm_size(points: np.ndarray) -> float:
    return float(np.linalg.norm(points[list(KNUCKLES)] - points[WRIST], axis=1).mean())


def normalize(landmarks: np.ndarray, width: int, height: int) -> tuple[np.ndarray, float]:
    """Return ((21, 3) float32 normalized landmarks, palm size in pixels)."""
    points = to_pixel_space(landmarks, width, height)
    size = palm_size(points)
    if size < MIN_PALM_PX:
        raise InvalidLandmarksError(f"Degenerate hand: palm size {size:.3g} px")
    return ((points - points[WRIST]) / size).astype(np.float32), size


def feature_vector(landmarks: np.ndarray, width: int, height: int) -> np.ndarray:
    """x0, y0, z0, ... x20, y20, z20 as float32."""
    return normalize(landmarks, width, height)[0].reshape(63)


def hand_features(hand, width: int, height: int) -> HandFeatures:
    """From a DetectedHand and the size of the image it was detected in."""
    shape, size = normalize(hand.landmarks, width, height)
    return HandFeatures(shape.reshape(63), hand.handedness, hand.handedness_score, size)
