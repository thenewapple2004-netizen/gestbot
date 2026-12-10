"""Made-up hand shapes for testing and illustration. Not real data."""

from __future__ import annotations

import numpy as np

# Pixel offsets from the wrist (y grows downwards, as in images): an upright open hand.
_OPEN = [
    (0, 0), (-30, -20), (-52, -42), (-68, -62), (-82, -80),
    (-28, -90), (-32, -125), (-34, -150), (-36, -172),
    (-4, -95), (-4, -135), (-4, -162), (-4, -186),
    (18, -90), (22, -125), (24, -150), (26, -170),
    (38, -80), (46, -105), (50, -124), (54, -142),
]


def hand(pose: str = "open") -> np.ndarray:
    """(21, 3) pixel offsets. "fist" folds the fingertips; "peace" keeps two up."""
    points = np.array([(x, y, 0.0) for x, y in _OPEN])
    folded = {"open": (), "fist": (5, 9, 13, 17), "peace": (13, 17)}[pose]
    for base in folded:
        for step, joint in enumerate(range(base + 1, base + 4), 1):
            points[joint] = points[base] + (0, 14 * step if step < 3 else 34, -8 * step)
    return points


def inverted(points: np.ndarray) -> np.ndarray:
    """Turned upside down (180 degrees in the image plane)."""
    return points * (-1, -1, 1)


def as_landmarks(points: np.ndarray, width: int, height: int, wrist=(0.5, 0.7)) -> np.ndarray:
    """Place pixel offsets in an image and express them as MediaPipe would."""
    placed = points + (wrist[0] * width, wrist[1] * height, 0)
    return placed / (width, height, width)
