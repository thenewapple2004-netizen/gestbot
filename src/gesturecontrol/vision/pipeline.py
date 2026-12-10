"""Camera frame -> hand detection -> display picture, with timing."""

from __future__ import annotations

import json
import time
from collections import Counter, deque
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from gesturecontrol.vision.config import REPOSITORY
from gesturecontrol.vision.drawing import draw_hands
from gesturecontrol.vision.hand_landmarker import DetectedHand, HandLandmarkerError
from gesturecontrol.vision.preview import draw_overlay, make_display_frame

DEFAULT_CONFIG = REPOSITORY / "configs" / "hand_preview.json"
SAMPLE_LIMIT = 100_000  # about an hour at 30 FPS


@dataclass(frozen=True)
class HandPreviewSettings:
    show_landmark_numbers: bool = False
    warmup_frames: int = 30
    max_consecutive_inference_failures: int = 30

    def __post_init__(self):
        if not isinstance(self.show_landmark_numbers, bool):
            raise ValueError("show_landmark_numbers must be true or false")
        if self.warmup_frames < 0 or self.max_consecutive_inference_failures < 1:
            raise ValueError("warmup_frames must be >= 0 and the failure limit >= 1")


def load_preview_settings(path: Path = DEFAULT_CONFIG) -> HandPreviewSettings:
    return HandPreviewSettings(**json.loads(Path(path).read_text(encoding="utf-8")))


def summarize(milliseconds) -> dict | None:
    """Count, mean, median and 95th percentile, or None without samples."""
    if not len(milliseconds):
        return None
    values = np.asarray(milliseconds, dtype=float)
    return {
        "samples": int(values.size),
        "mean_ms": round(float(values.mean()), 2),
        "median_ms": round(float(np.median(values)), 2),
        "p95_ms": round(float(np.percentile(values, 95)), 2),
    }


class HandPipeline:
    """Call it with each camera frame; it returns the picture to show.

    The captured frame goes to the model unmirrored and unchanged. Mirroring and
    drawing happen on a separate display copy.
    """

    def __init__(
        self,
        landmarker,
        settings: HandPreviewSettings = HandPreviewSettings(),
        mirror: bool = True,
        camera_index: int = 0,
        clock: Callable[[], float] = time.perf_counter,
    ):
        self._landmarker = landmarker
        self.settings = settings
        self.mirror = mirror
        self.camera_index = camera_index
        self._clock = clock
        self._start = clock()
        self._last_timestamp = -1
        self._consecutive_failures = 0
        self.frames = 0
        self.inference_failures = 0
        self.hands_per_frame: Counter = Counter()
        self.hands: list[DetectedHand] = []  # results for the latest frame only
        self._inference: deque = deque(maxlen=SAMPLE_LIMIT)  # (hand count, ms)
        self._processing: deque = deque(maxlen=SAMPLE_LIMIT)
        self._loop_times: deque = deque(maxlen=SAMPLE_LIMIT)

    def next_timestamp_ms(self) -> int:
        """Milliseconds since start, forced to increase even within one millisecond."""
        elapsed = int((self._clock() - self._start) * 1000)
        self._last_timestamp = max(elapsed, self._last_timestamp + 1)
        return self._last_timestamp

    def process(self, frame: np.ndarray) -> tuple[list[DetectedHand] | None, float]:
        """Run detection. Returns (hands, inference ms); hands is None on failure."""
        start = self._clock()
        try:
            hands = self._landmarker.detect_for_video(frame, self.next_timestamp_ms())
        except HandLandmarkerError:
            self.inference_failures += 1
            self._consecutive_failures += 1
            self.hands = []  # never keep showing an earlier result
            if self._consecutive_failures >= self.settings.max_consecutive_inference_failures:
                raise
            return None, (self._clock() - start) * 1000
        self._consecutive_failures = 0
        self.hands = hands
        return hands, (self._clock() - start) * 1000

    def __call__(self, frame: np.ndarray, fps: float) -> np.ndarray:
        start = self._clock()
        hands, inference_ms = self.process(frame)
        height, width = frame.shape[:2]
        display = make_display_frame(frame, self.mirror)
        draw_hands(display, self.hands, self.mirror, self.settings.show_landmark_numbers)
        if hands is None:
            status = "Detection failed on this frame"
        elif not hands:
            status = "No hand detected"
        else:
            status = "Handedness: " + ", ".join(hand.handedness for hand in hands)
        draw_overlay(display, [
            "Gestro",
            f"Hands: {len(self.hands)}",
            f"Processed FPS: {fps:.1f}",
            f"Inference: {inference_ms:.1f} ms",
            f"Resolution: {width}x{height}   Camera: {self.camera_index}",
            status,
            "Press Q or Esc to quit",
        ])
        end = self._clock()

        self.frames += 1
        if self.frames > self.settings.warmup_frames:
            self._loop_times.append(end)
            self._processing.append((end - start) * 1000)
            if hands is not None:
                self._inference.append((len(hands), inference_ms))
                self.hands_per_frame[len(hands)] += 1
        return display

    def statistics(self) -> dict:
        """Timing after the warm-up frames. Camera waiting time is not in "processing"."""
        loop = self._loop_times
        span = loop[-1] - loop[0] if len(loop) > 1 else 0.0
        return {
            "frames_total": self.frames,
            "warmup_frames_excluded": min(self.frames, self.settings.warmup_frames),
            "measured_seconds": round(span, 1),
            "processed_fps": round((len(loop) - 1) / span, 1) if span > 0 else None,
            "inference": summarize([ms for _, ms in self._inference]),
            "inference_by_hands_detected": {
                str(count): summarize([ms for n, ms in self._inference if n == count])
                for count in sorted(self.hands_per_frame)
            },
            "frame_processing": summarize(self._processing),
            "frames_by_hands_detected": {str(k): v for k, v in sorted(self.hands_per_frame.items())},
            "inference_failures": self.inference_failures,
        }
