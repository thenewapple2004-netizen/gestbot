"""Live preview window. Display only: captured frames are never modified."""

from __future__ import annotations

import time
from collections.abc import Callable

import cv2
import numpy as np

from gesturecontrol.utils.fps import FpsMeter
from gesturecontrol.vision.camera import Camera

ESCAPE = 27


class PreviewError(Exception):
    """OpenCV could not show or update the window."""


def make_display_frame(frame: np.ndarray, mirror: bool) -> np.ndarray:
    """Return a new image for the screen; `frame` stays as captured.

    Detection must use the captured frame, because mirroring swaps left and
    right hands.
    """
    return cv2.flip(frame, 1) if mirror else frame.copy()


def draw_overlay(image: np.ndarray, lines: list[str]) -> np.ndarray:
    """Draw text on a display image (after mirroring, so it reads correctly)."""
    for number, text in enumerate(lines):
        origin = (10, 24 + 22 * number)
        # A dark outline keeps the text readable on any background.
        for color, thickness in (((0, 0, 0), 3), ((255, 255, 255), 1)):
            cv2.putText(image, text, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                        color, thickness, cv2.LINE_AA)
    return image


def should_exit(key: int) -> bool:
    return key in (ESCAPE, ord("q"), ord("Q"))


def run_preview(
    camera: Camera,
    max_seconds: float | None = None,
    gui=cv2,
    render: Callable[[np.ndarray, float], np.ndarray] | None = None,
    on_key: Callable[[int], None] | None = None,
) -> dict:
    """Show the live image until Q, Escape, window close or `max_seconds`.

    `render(frame, fps)` may supply the picture to show; it must not modify
    `frame`. The caller owns the camera and releases it.
    """
    settings = camera.settings
    title = settings.window_title
    meter = FpsMeter()
    frames, reason, start = 0, "time limit", time.perf_counter()
    created = False
    read_ms, window_ms = [], []  # camera waiting time, and showing plus key handling
    try:
        gui.namedWindow(title, cv2.WINDOW_AUTOSIZE)
        created = True
        while max_seconds is None or time.perf_counter() - start < max_seconds:
            read_start = time.perf_counter()
            frame = camera.read()
            read_ms.append((time.perf_counter() - read_start) * 1000)
            shown_ms = 0.0
            if frame is not None:
                meter.tick()
                frames += 1
                if render is not None:
                    display = render(frame, meter.fps)
                else:
                    height, width = frame.shape[:2]
                    display = draw_overlay(
                        make_display_frame(frame, settings.mirror_preview),
                        ["Gestro", f"FPS: {meter.fps:.1f}", f"Resolution: {width}x{height}",
                         f"Camera: {settings.camera_index}", "Press Q or Esc to quit"],
                    )
                show_start = time.perf_counter()
                gui.imshow(title, display)
                shown_ms = (time.perf_counter() - show_start) * 1000
            # waitKey also lets the window redraw and respond.
            wait_start = time.perf_counter()
            key = gui.waitKey(1) & 0xFF
            window_ms.append(shown_ms + (time.perf_counter() - wait_start) * 1000)
            if should_exit(key):
                reason = "key"
                break
            if on_key is not None and key != 0xFF:
                on_key(key)
            if frames and gui.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                reason = "window closed"
                break
    except KeyboardInterrupt:
        reason = "Ctrl+C"
    except cv2.error as error:
        raise PreviewError(
            f"OpenCV window error: {error}. A desktop session and the non-headless "
            "OpenCV package are required."
        ) from error
    finally:
        if created:
            gui.destroyAllWindows()
    elapsed = time.perf_counter() - start
    return {
        "exit_reason": reason,
        "frames_shown": frames,
        "seconds": elapsed,
        "loop_fps_average": frames / elapsed if elapsed > 0 else 0.0,
        "camera_read_ms": read_ms,
        "window_ms": window_ms,
    }
