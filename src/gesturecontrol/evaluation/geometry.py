"""Boxes, crops, coordinate mapping and one-to-one matching.

Boxes are [left, top, width, height] in pixels of the original image.
"""

from __future__ import annotations

import math
from itertools import permutations

import cv2
import numpy as np

from gesturecontrol.dataset.quality import iou


def landmark_box(points: np.ndarray) -> list[float]:
    """Smallest box around (21, 2) pixel landmarks."""
    low, high = points.min(axis=0), points.max(axis=0)
    return [float(low[0]), float(low[1]), float(high[0] - low[0]), float(high[1] - low[1])]


def containment(points: np.ndarray, box) -> float:
    """Share of landmarks that lie inside the box."""
    x, y, w, h = box
    inside = ((points[:, 0] >= x) & (points[:, 0] <= x + w)
              & (points[:, 1] >= y) & (points[:, 1] <= y + h))
    return float(inside.mean())


def crop_region(box, padding: float, width: int, height: int) -> tuple[int, int, int, int]:
    """(x0, y0, x1, y1) of the box enlarged by `padding` of its size on each side."""
    x, y, w, h = box
    x0 = max(0, math.floor(x - padding * w))
    y0 = max(0, math.floor(y - padding * h))
    x1 = min(width, math.ceil(x + w + padding * w))
    y1 = min(height, math.ceil(y + h + padding * h))
    if x1 <= x0 or y1 <= y0:
        raise ValueError(f"Empty crop for box {box} in a {width}x{height} image")
    return x0, y0, x1, y1


def square_pad(image: np.ndarray) -> tuple[np.ndarray, tuple[int, int]]:
    """Add black borders to the shorter side. No resizing. Returns (image, (dx, dy))."""
    height, width = image.shape[:2]
    side = max(height, width)
    dx, dy = (side - width) // 2, (side - height) // 2
    padded = cv2.copyMakeBorder(
        image, dy, side - height - dy, dx, side - width - dx, cv2.BORDER_CONSTANT, value=(0, 0, 0)
    )
    return padded, (dx, dy)


def to_original(landmarks: np.ndarray, input_size, pad=(0, 0), origin=(0, 0)) -> np.ndarray:
    """Normalized landmarks of the detector input -> original-image pixels.

    input_size is (width, height) of what the detector saw, pad the border added
    to it, origin the top-left corner of the crop in the original image.
    """
    return landmarks[:, :2] * np.array(input_size) - np.array(pad) + np.array(origin)


def match(detections, boxes, min_iou: float, min_containment: float, margin: float):
    """One-to-one matching of detected hands to annotated boxes.

    A pair is allowed when the IoU of the landmark box and the annotated box is at
    least min_iou and at least min_containment of the landmarks are inside it.
    A detection that fits two boxes almost equally well (IoU within `margin`) is
    ambiguous and not used. Among allowed assignments the one with most pairs,
    then the largest total IoU, wins.

    Returns (pairs {box_index: detection_index}, ambiguous detections,
    unmatched detections, scores {(box, detection): (iou, containment)}).
    """
    scores = {
        (b, d): (iou(boxes[b], landmark_box(points)), containment(points, boxes[b]))
        for b in range(len(boxes)) for d, points in enumerate(detections)
    }
    allowed = {k: s[0] for k, s in scores.items() if s[0] >= min_iou and s[1] >= min_containment}
    ambiguous = set()
    for d in range(len(detections)):
        values = sorted((v for (_, det), v in allowed.items() if det == d), reverse=True)
        if len(values) > 1 and values[0] - values[1] < margin:
            ambiguous.add(d)
    usable = {k: v for k, v in allowed.items() if k[1] not in ambiguous}
    slots = list(range(len(detections))) + [None] * len(boxes)
    best, best_key = {}, (0, 0.0)
    for choice in set(permutations(slots, len(boxes))):
        pairs = {b: d for b, d in enumerate(choice) if (b, d) in usable}
        key = (len(pairs), sum(usable[b, d] for b, d in pairs.items()))
        if key > best_key:
            best, best_key = pairs, key
    unmatched = set(range(len(detections))) - set(best.values()) - ambiguous
    return best, ambiguous, unmatched, scores


def hand_outcome(box: int, pairs: dict, ambiguous: set, detections: int, scores: dict) -> str:
    """What happened to one annotated box, from the result of match()."""
    if box in pairs:
        return "matched"
    near = [d for d in range(detections) if scores[box, d][0] > 0]
    if any(d in ambiguous for d in near):
        return "ambiguous"
    if not detections:
        return "no_detection"
    if not near and any(other != box for other in pairs):
        return "other_hand_only"
    return "poor_overlap"
