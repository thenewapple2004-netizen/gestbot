"""33 distances, angles and ratios computed from the 63 normalized coordinates.

All are unchanged by rotating or mirroring the hand; orientation stays available
because the 63 coordinates are kept beside them. Distances are in palm units,
angles are divided by pi (1 = straight line). A zero-length vector gives 0.
"""

from __future__ import annotations

import numpy as np

from gesturecontrol.features import normalization as nz

VERSION = "geom-v1"
EPSILON = 1e-6  # palm units; anything shorter has no direction
FINGERS = ("thumb", "index", "middle", "ring", "pinky")
# base, first joint, second joint, tip
CHAINS = ((1, 2, 3, 4), (5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20))
DISTANCES = {
    "tips_thumb_index": (4, 8), "tips_index_middle": (8, 12), "tips_middle_ring": (12, 16),
    "tips_ring_pinky": (16, 20), "thumb_tip_middle_tip": (4, 12), "thumb_tip_ring_tip": (4, 16),
    "thumb_tip_pinky_tip": (4, 20), "thumb_tip_index_base": (4, 5),
    "thumb_tip_pinky_base": (4, 17),
    **{f"wrist_{finger}_tip": (0, chain[3]) for finger, chain in zip(FINGERS, CHAINS)},
}
SPREADS = (("thumb", "index"), ("index", "middle"), ("middle", "ring"), ("ring", "pinky"))
NAMES = (
    tuple(f"dist_{name}" for name in DISTANCES)
    + tuple(f"straightness_{finger}" for finger in FINGERS)
    + tuple(f"angle_{finger}_joint{joint}" for finger in FINGERS for joint in (1, 2))
    + tuple(f"spread_{a}_{b}" for a, b in SPREADS)
)


def schema() -> dict:
    return {
        "version": VERSION, "names": list(NAMES), "dtype": "float32", "epsilon": EPSILON,
        "distance": "||p_a - p_b|| in palm units", "pairs": {k: list(v) for k, v in DISTANCES.items()},
        "straightness": "||tip - base|| / (sum of the three segment lengths)",
        "angle": "arccos of unit(previous - joint) . unit(next - joint), divided by pi",
        "spread": "angle between (tip - base) of neighbouring fingers, divided by pi",
        "chains": [list(c) for c in CHAINS],
    }


def _length(vectors: np.ndarray) -> np.ndarray:
    return np.linalg.norm(vectors, axis=-1)


def _angle(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    la, lb = _length(a), _length(b)
    valid = (la > EPSILON) & (lb > EPSILON)
    cosine = np.divide((a * b).sum(axis=-1), la * lb, out=np.ones_like(la), where=valid)
    return np.where(valid, np.arccos(np.clip(cosine, -1, 1)) / np.pi, 0.0)


def geometry_features(X: np.ndarray) -> np.ndarray:
    """(n, 63) normalized coordinates -> (n, 33) float32."""
    nz.validate_features(X)
    points = np.atleast_2d(X).reshape(-1, 21, 3).astype(np.float64)
    columns = [_length(points[:, a] - points[:, b]) for a, b in DISTANCES.values()]
    for chain in CHAINS:
        base, tip = points[:, chain[0]], points[:, chain[3]]
        path = sum(_length(points[:, b] - points[:, a]) for a, b in zip(chain, chain[1:]))
        columns.append(np.divide(_length(tip - base), path, out=np.zeros_like(path),
                                 where=path > EPSILON))
    for chain in CHAINS:
        for before, joint, after in (chain[:3], chain[1:]):
            columns.append(_angle(points[:, before] - points[:, joint],
                                  points[:, after] - points[:, joint]))
    direction = {finger: points[:, c[3]] - points[:, c[0]] for finger, c in zip(FINGERS, CHAINS)}
    columns += [_angle(direction[a], direction[b]) for a, b in SPREADS]
    return np.stack(columns, axis=1).astype(np.float32)
