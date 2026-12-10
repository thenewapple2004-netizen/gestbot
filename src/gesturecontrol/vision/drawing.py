"""Draw detected hands on a display image."""

from __future__ import annotations

import cv2
import numpy as np

from gesturecontrol.vision.hand_landmarker import DetectedHand

# Which landmarks are joined by a "bone". Copied from MediaPipe's list (a test
# checks they agree) so that the camera process never has to load MediaPipe.
HAND_CONNECTIONS = (
    (0, 1), (1, 5), (9, 13), (13, 17), (5, 9), (0, 17), (1, 2), (2, 3), (3, 4),
    (5, 6), (6, 7), (7, 8), (9, 10), (10, 11), (11, 12), (13, 14), (14, 15), (15, 16),
    (17, 18), (18, 19), (19, 20),
)
# One colour per detected hand (BGR). Colour does not encode left or right.
HAND_COLORS = ((0, 220, 0), (0, 170, 255))


def to_pixels(landmarks: np.ndarray, width: int, height: int, mirror: bool) -> np.ndarray:
    """Convert normalized (x, y) to integer pixel positions on the display image.

    Landmarks come from the unmirrored camera frame. For a mirrored display the
    column is reflected the same way cv2.flip reflects pixels.
    Points can lie outside the image when a hand is partly out of view.
    """
    columns = np.round(landmarks[:, 0] * width).astype(int)
    rows = np.round(landmarks[:, 1] * height).astype(int)
    if mirror:
        columns = width - 1 - columns
    return np.stack([columns, rows], axis=1)


def draw_label(image: np.ndarray, text: str, origin: tuple[int, int], color=(255, 255, 255)):
    for shade, thickness in (((0, 0, 0), 3), (color, 1)):
        cv2.putText(image, text, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.5, shade,
                    thickness, cv2.LINE_AA)


def draw_hands(
    display: np.ndarray, hands: list[DetectedHand], mirror: bool, show_numbers: bool = False
) -> np.ndarray:
    """Draw skeletons and labels onto `display`, which is already mirrored if requested."""
    height, width = display.shape[:2]
    for number, hand in enumerate(hands):
        color = HAND_COLORS[number % len(HAND_COLORS)]
        points = [tuple(int(v) for v in p) for p in to_pixels(hand.landmarks, width, height, mirror)]
        for start, end in HAND_CONNECTIONS:
            cv2.line(display, points[start], points[end], color, 2, cv2.LINE_AA)
        for index, point in enumerate(points):
            cv2.circle(display, point, 4, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(display, point, 3, color, -1, cv2.LINE_AA)
            if show_numbers:
                draw_label(display, str(index), (point[0] + 4, point[1] - 4))
        # Text is drawn after mirroring, so it always reads left to right.
        wrist_x, wrist_y = points[0]
        draw_label(
            display,
            f"{hand.handedness} (handedness {hand.handedness_score:.2f})",
            (min(max(wrist_x - 60, 5), max(width - 220, 5)), min(max(wrist_y + 22, 15), height - 8)),
            color,
        )
    return display
