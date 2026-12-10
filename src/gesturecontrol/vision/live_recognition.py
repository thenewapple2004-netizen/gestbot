"""The hand preview pipeline with gesture recognition added. No robot commands."""

from __future__ import annotations

import cv2
import numpy as np

from gesturecontrol.vision.drawing import HAND_COLORS, draw_hands, draw_label, to_pixels
from gesturecontrol.vision.pipeline import HandPipeline, HandPreviewSettings, summarize
from gesturecontrol.vision.preview import draw_overlay, make_display_frame

STAGES = ("normalization_ms", "geometry_ms", "forest_ms", "drawing_ms")


class RecognitionPipeline(HandPipeline):
    """results always describes the latest frame only; nothing is carried over."""

    def __init__(self, landmarker, recognizer, settings: HandPreviewSettings = HandPreviewSettings(),
                 mirror: bool = True, camera_index: int = 0, guide=None, **keywords):
        super().__init__(landmarker, settings, mirror, camera_index, **keywords)
        self.recognizer = recognizer
        self.guide = guide
        self.results: list = []
        self._stages: dict[str, list] = {name: [] for name in STAGES}
        self.handedness_pairs = 0  # consecutive single-hand frames
        self.handedness_flips = 0
        self.label_changes_with_flip = 0
        self.label_changes_without_flip = 0
        self._previous = None

    def _track_stability(self) -> None:
        current = self.results[0] if len(self.results) == 1 else None
        if current and self._previous:
            self.handedness_pairs += 1
            flipped = current.handedness != self._previous.handedness
            self.handedness_flips += flipped
            if current.label != self._previous.label:
                if flipped:
                    self.label_changes_with_flip += 1
                else:
                    self.label_changes_without_flip += 1
        self._previous = current

    def __call__(self, frame: np.ndarray, fps: float) -> np.ndarray:
        start = self._clock()
        self.results = []  # cleared first, so a failure can never leave an old answer
        hands, inference_ms = self.process(frame)
        height, width = frame.shape[:2]
        if self.hands:
            self.results = self.recognizer.recognize(self.hands, width, height)
        timing = self.recognizer.last_timing if self.hands else None
        self._track_stability()

        drawing_start = self._clock()
        display = make_display_frame(frame, self.mirror)
        draw_hands(display, self.hands, self.mirror, self.settings.show_landmark_numbers)
        areas = [float(np.ptp(h.landmarks[:, 0]) * np.ptp(h.landmarks[:, 1])) for h in self.hands]
        order = sorted(range(len(self.results)), key=lambda i: -areas[i])
        if self.guide is not None:
            self.guide.observe([self.results[i] for i in order])
        hidden = self.guide is not None and self.guide.hides_predictions
        total_ms = (self._clock() - start) * 1000
        lines = ["Gestro recognition - no robot commands",
                 f"FPS {fps:.1f}   MediaPipe {inference_ms:.1f} ms   total {total_ms:.1f} ms"]
        if hands is None:
            lines.append("Detection failed on this frame")
        elif not hands:
            lines.append("No hand detected")
        elif hidden:
            lines.append(f"Hands: {len(hands)}  (answers hidden during the trial)")
        else:
            lines += [f"{r.handedness} hand: {r.text()}" for r in self.results]
            for number, (hand, result) in enumerate(zip(self.hands, self.results)):
                points = to_pixels(hand.landmarks, width, height, self.mirror)
                x = int(np.clip(points[:, 0].min(), 5, max(width - 260, 5)))
                y = int(np.clip(points[:, 1].min() - 10, 90, height - 8))
                draw_label(display, result.text(), (x, y), HAND_COLORS[number % len(HAND_COLORS)])
        lines.append("Scores are tree votes, not certainty.  Q/Esc quits")
        draw_overlay(display, lines)
        if self.guide is not None:
            self.guide.draw(display)
        end = self._clock()

        self.frames += 1
        if self.frames > self.settings.warmup_frames:
            self._loop_times.append(end)
            self._processing.append((end - start) * 1000)
            self._stages["drawing_ms"].append((end - drawing_start) * 1000)
            if hands is not None:
                self._inference.append((len(hands), inference_ms))
                self.hands_per_frame[len(hands)] += 1
            if timing:
                for name, value in timing.items():
                    self._stages[name].append(value)
        return display

    def statistics(self) -> dict:
        result = super().statistics()
        result["stages"] = {name: summarize(values) for name, values in self._stages.items()}
        result["handedness_stability"] = {
            "consecutive_single_hand_pairs": self.handedness_pairs,
            "handedness_flips": self.handedness_flips,
            "label_changes_on_flip_frames": self.label_changes_with_flip,
            "label_changes_on_other_frames": self.label_changes_without_flip,
        }
        return result


def draw_skeleton(display: np.ndarray, points: np.ndarray, corner: tuple[int, int], size: int,
                  connections, title: str, mirror: bool) -> None:
    """A small picture of a reference pose: (21, 3) wrist-centred points in a box."""
    x0, y0 = corner
    cv2.rectangle(display, (x0, y0), (x0 + size, y0 + size), (35, 35, 35), -1)
    flat = points[:, :2] * np.array([-1.0 if mirror else 1.0, 1.0])
    low, high = flat.min(axis=0), flat.max(axis=0)
    scale = (size - 50) / max(float((high - low).max()), 1e-6)
    placed = (flat - (low + high) / 2) * scale + np.array([x0 + size / 2, y0 + size / 2 + 10])
    pixels = [(int(a), int(b)) for a, b in placed]
    for a, b in connections:
        cv2.line(display, pixels[a], pixels[b], (0, 220, 0), 2, cv2.LINE_AA)
    for index, point in enumerate(pixels):
        thumb = 1 <= index <= 4
        cv2.circle(display, point, 4 if thumb or index == 0 else 3,
                   (0, 170, 255) if thumb else (255, 255, 255), -1, cv2.LINE_AA)
    draw_label(display, title, (x0 + 6, y0 + 18))
