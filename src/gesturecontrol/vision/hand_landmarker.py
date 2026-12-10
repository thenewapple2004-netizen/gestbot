"""Hand landmark detection for still images and video frames (MediaPipe Tasks API)."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from gesturecontrol.vision import isolation
from gesturecontrol.vision.config import LandmarkerOptions, ModelSpec
from gesturecontrol.vision.model_assets import read_verified_model

LANDMARK_COUNT = 21


class HandLandmarkerError(Exception):
    """Base error for detection problems."""


class UnsupportedMediaPipeError(HandLandmarkerError):
    pass


class InvalidImageError(HandLandmarkerError):
    pass


class IsolationRequiredError(HandLandmarkerError):
    pass


@dataclass(frozen=True)
class DetectedHand:
    handedness: str  # "Left" or "Right", the person's own hand in an unmirrored image
    handedness_score: float
    landmarks: np.ndarray  # (21, 3): x, y as fractions of image size, z relative to the wrist
    world_landmarks: np.ndarray | None  # (21, 3): estimated metres around the hand centre


def _load_mediapipe():
    try:
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        vision.HandLandmarker, vision.HandLandmarkerOptions, vision.RunningMode.IMAGE
        vision.RunningMode.VIDEO
        BaseOptions.Delegate.CPU, mp.Image, mp.ImageFormat.SRGB
    except (ImportError, AttributeError, OSError) as error:
        raise UnsupportedMediaPipeError(
            f"This MediaPipe installation lacks the Tasks Hand Landmarker API: {error}"
        ) from error
    return mp, BaseOptions, vision


def to_rgb(image_bgr: np.ndarray) -> np.ndarray:
    """Validate an OpenCV image and convert it from BGR to RGB."""
    if not isinstance(image_bgr, np.ndarray):
        raise InvalidImageError(
            f"Expected a NumPy image, got {type(image_bgr).__name__}. "
            "cv2.imread returns None when it cannot read a file."
        )
    if image_bgr.dtype != np.uint8 or image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
        raise InvalidImageError(
            f"Expected uint8 image of shape (height, width, 3), got "
            f"{image_bgr.dtype} {image_bgr.shape}."
        )
    if 0 in image_bgr.shape:
        raise InvalidImageError("The image is empty.")
    return np.ascontiguousarray(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB))


def _to_array(points) -> np.ndarray:
    array = np.array([[p.x, p.y, p.z] for p in points], dtype=np.float32)
    if array.shape != (LANDMARK_COUNT, 3) or not np.isfinite(array).all():
        raise HandLandmarkerError(f"MediaPipe returned unexpected landmarks: shape {array.shape}")
    return array


def parse_result(result) -> list[DetectedHand]:
    """Turn a MediaPipe result into checked, plain data. No hands gives []."""
    world = result.hand_world_landmarks or []
    hands = []
    for index, points in enumerate(result.hand_landmarks):
        category = result.handedness[index][0]
        hands.append(
            DetectedHand(
                handedness=category.category_name,
                handedness_score=float(category.score),
                landmarks=_to_array(points),
                world_landmarks=_to_array(world[index]) if index < len(world) else None,
            )
        )
    return hands


class HandLandmarker:
    """Load once, call detect() many times, then close (or use `with`)."""

    def __init__(self, spec: ModelSpec, options: LandmarkerOptions = LandmarkerOptions()):
        self._mp, base_options, vision = _load_mediapipe()
        model = read_verified_model(spec)  # raises ModelAssetError
        self.running_mode = options.running_mode
        self._last_timestamp_ms = -1
        # MediaPipe sends usage metrics, so it may only start without network access.
        # There is deliberately no switch to turn this check off.
        if not isolation.is_isolated():
            raise IsolationRequiredError(
                "MediaPipe may only run inside the no-network sandbox. Use "
                "vision.isolated_client (IsolatedImageLandmarker or IsolatedVideoLandmarker); "
                "for tests run: python scripts/run_tests_isolated.py"
            )
        try:
            self._task = vision.HandLandmarker.create_from_options(
                vision.HandLandmarkerOptions(
                    # Passing bytes avoids Windows path problems, and these exact
                    # bytes are the ones whose checksum was verified.
                    base_options=base_options(
                        model_asset_buffer=model, delegate=base_options.Delegate.CPU
                    ),
                    running_mode=getattr(vision.RunningMode, options.running_mode),
                    num_hands=options.num_hands,
                    min_hand_detection_confidence=options.min_hand_detection_confidence,
                    min_hand_presence_confidence=options.min_hand_presence_confidence,
                    min_tracking_confidence=options.min_tracking_confidence,
                )
            )
        except Exception as error:  # MediaPipe raises several unrelated types
            raise HandLandmarkerError(f"Could not initialize the hand landmarker: {error}") from error

    def _prepare(self, image_bgr: np.ndarray, mode: str):
        if self._task is None:
            raise HandLandmarkerError("The hand landmarker is already closed.")
        if self.running_mode != mode:
            raise HandLandmarkerError(
                f"This landmarker was created in {self.running_mode} mode, not {mode}."
            )
        return self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=to_rgb(image_bgr))

    def detect(self, image_bgr: np.ndarray) -> list[DetectedHand]:
        """IMAGE mode: every picture is treated independently."""
        image = self._prepare(image_bgr, "IMAGE")
        try:
            result = self._task.detect(image)
        except Exception as error:  # MediaPipe raises several unrelated types
            raise HandLandmarkerError(f"Inference failed: {error}") from error
        return parse_result(result)

    def detect_for_video(self, image_bgr: np.ndarray, timestamp_ms: int) -> list[DetectedHand]:
        """VIDEO mode: frames in order, each with a larger timestamp than the last."""
        image = self._prepare(image_bgr, "VIDEO")
        if not isinstance(timestamp_ms, int) or timestamp_ms <= self._last_timestamp_ms:
            raise HandLandmarkerError(
                f"Timestamps must be strictly increasing integers: got {timestamp_ms!r} "
                f"after {self._last_timestamp_ms}."
            )
        self._last_timestamp_ms = timestamp_ms
        try:
            result = self._task.detect_for_video(image, timestamp_ms)
        except Exception as error:
            raise HandLandmarkerError(f"Inference failed: {error}") from error
        return parse_result(result)

    def close(self) -> None:
        if self._task is not None:
            self._task.close()
            self._task = None

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        self.close()
