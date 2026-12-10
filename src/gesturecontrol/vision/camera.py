"""Webcam capture with OpenCV. Frames are never saved or transmitted."""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from gesturecontrol.vision.config import REPOSITORY

DEFAULT_CONFIG = REPOSITORY / "configs" / "webcam.json"

# "dshow" = DirectShow, "msmf" = Media Foundation, "auto" = let OpenCV choose.
BACKENDS = {"dshow": cv2.CAP_DSHOW, "msmf": cv2.CAP_MSMF, "auto": cv2.CAP_ANY}

TROUBLESHOOTING = (
    "Possible causes: no camera at this index; another application (Teams, Zoom, "
    "browser) is using it; Windows Settings > Privacy & security > Camera blocks "
    "desktop apps; a privacy shutter or function key has disabled it; driver problem. "
    "Try another --backend or --camera index."
)


class CameraError(Exception):
    """The camera could not be opened or stopped delivering frames."""


@dataclass(frozen=True)
class CameraSettings:
    """Requested settings. The camera is free to deliver something else."""

    camera_index: int = 0
    width: int = 640
    height: int = 480
    fps: int = 30
    backend: str = "msmf"
    mirror_preview: bool = True
    window_title: str = "Gestro"
    max_consecutive_failures: int = 30

    def __post_init__(self):
        for name, minimum in (("camera_index", 0), ("width", 1), ("height", 1),
                              ("fps", 1), ("max_consecutive_failures", 1)):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
                raise ValueError(f"{name} must be an integer of at least {minimum}, got {value!r}")
        if self.backend not in BACKENDS:
            raise ValueError(f"backend must be one of {sorted(BACKENDS)}, got {self.backend!r}")
        if not isinstance(self.mirror_preview, bool):
            raise ValueError("mirror_preview must be true or false")
        if not self.window_title.strip():
            raise ValueError("window_title must not be empty")


def load_camera_settings(path: Path = DEFAULT_CONFIG, **overrides) -> CameraSettings:
    """Read the JSON settings. Overrides that are None are ignored."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    data.update({key: value for key, value in overrides.items() if value is not None})
    return CameraSettings(**data)


def is_valid_frame(frame) -> bool:
    """A usable frame is a non-empty uint8 BGR image."""
    return (
        isinstance(frame, np.ndarray)
        and frame.dtype == np.uint8
        and frame.ndim == 3
        and frame.shape[2] == 3
        and frame.size > 0
    )


class Camera:
    """One opened camera. Use as `with Camera(settings) as camera:`."""

    def __init__(
        self,
        settings: CameraSettings = CameraSettings(),
        capture_factory: Callable = cv2.VideoCapture,
        retry_delay: float = 0.03,
    ):
        self.settings = settings
        self._factory = capture_factory
        self._retry_delay = retry_delay
        self._capture = None
        self._consecutive_failures = 0
        self.failed_reads = 0
        self.open_seconds = 0.0
        self.frame_size: tuple[int, int] | None = None  # (width, height) actually received
        self.warnings: list[str] = []

    @property
    def is_open(self) -> bool:
        return self._capture is not None

    def open(self) -> "Camera":
        """Open the device, request the settings and wait for a first frame."""
        if self.is_open:
            return self  # never initialize twice
        settings = self.settings
        start = time.perf_counter()
        self.warnings, self.failed_reads, self._consecutive_failures = [], 0, 0
        try:
            self._capture = self._factory(settings.camera_index, BACKENDS[settings.backend])
            if not self._capture.isOpened():
                raise CameraError(
                    f"Could not open camera {settings.camera_index} "
                    f"({settings.backend}). {TROUBLESHOOTING}"
                )
            for prop, value, name in (
                (cv2.CAP_PROP_FRAME_WIDTH, settings.width, "width"),
                (cv2.CAP_PROP_FRAME_HEIGHT, settings.height, "height"),
                (cv2.CAP_PROP_FPS, settings.fps, "fps"),
            ):
                if not self._capture.set(prop, value):
                    self.warnings.append(f"The camera did not accept the requested {name}={value}.")
            # An opened device can still fail to deliver, so insist on one frame.
            frame = self.read()
            while frame is None:
                frame = self.read()
        except cv2.error as error:
            self.release()
            raise CameraError(f"OpenCV could not initialize the camera: {error}") from error
        except BaseException:
            self.release()
            raise
        self.open_seconds = time.perf_counter() - start
        if self.frame_size != (settings.width, settings.height):
            self.warnings.append(
                f"Requested {settings.width}x{settings.height}, "
                f"receiving {self.frame_size[0]}x{self.frame_size[1]}."
            )
        if frame.mean() < 2:
            self.warnings.append("The first frame is almost black: the camera may be covered or blocked.")
        return self

    def read(self) -> np.ndarray | None:
        """Return the next BGR frame, or None for a single failed read.

        Raises CameraError after too many failures in a row.
        """
        if not self.is_open:
            raise CameraError("The camera is not open.")
        ok, frame = self._capture.read()
        if ok and is_valid_frame(frame):
            self._consecutive_failures = 0
            self.frame_size = (frame.shape[1], frame.shape[0])
            return frame
        self.failed_reads += 1
        self._consecutive_failures += 1
        if self._consecutive_failures >= self.settings.max_consecutive_failures:
            raise CameraError(
                f"No valid frame after {self._consecutive_failures} attempts. "
                f"The camera may have been disconnected or taken over. {TROUBLESHOOTING}"
            )
        time.sleep(self._retry_delay)
        return None

    def reported_properties(self) -> dict:
        """What the driver claims. This is not a measurement."""
        if not self.is_open:
            raise CameraError("The camera is not open.")
        return {
            "backend": self._capture.getBackendName(),
            "width": self._capture.get(cv2.CAP_PROP_FRAME_WIDTH),
            "height": self._capture.get(cv2.CAP_PROP_FRAME_HEIGHT),
            "fps": self._capture.get(cv2.CAP_PROP_FPS),
        }

    def release(self) -> None:
        if self._capture is not None:
            capture, self._capture = self._capture, None
            capture.release()

    def __enter__(self) -> "Camera":
        return self.open()

    def __exit__(self, *exc_info) -> None:
        self.release()
