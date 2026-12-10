"""Send images to the sandboxed worker. This side never loads MediaPipe."""

from __future__ import annotations

import json
import os
import tempfile
import threading
import time

import numpy as np

from gesturecontrol.vision import isolation
from gesturecontrol.vision.hand_landmarker import DetectedHand, HandLandmarkerError


def _to_hand(hand: dict) -> DetectedHand:
    world = hand["world"]
    return DetectedHand(hand["handedness"], hand["score"],
                        np.array(hand["landmarks"], np.float32),
                        None if world is None else np.array(world, np.float32))


def _pipe() -> tuple[int, int]:
    """An unnamed pipe with a 1 MB buffer: (read descriptor, write descriptor)."""
    import _winapi
    import msvcrt

    read, write = _winapi.CreatePipe(None, 1 << 20)
    return msvcrt.open_osfhandle(read, os.O_RDONLY), msvcrt.open_osfhandle(write, 0)


class _IsolatedLandmarker:
    """MediaPipe runs in the sandbox; the subclasses give HandLandmarker's methods.

    Frames go through unnamed pipes that only these two processes hold. Any
    failure of the sandbox raises; there is no unrestricted fallback.
    """

    def __init__(self, timeout_s: float = 20.0):
        self._timeout = timeout_s
        self.round_trip_ms: list[float] = []
        self.worker_ms: list[float] = []
        self.exit_code: int | None = None
        self.last_inference_ms: float | None = None  # time inside the worker
        self.blocked_uploads = 0  # failed telemetry uploads seen in the worker's log
        child_in, to_child = _pipe()
        from_child, child_out = _pipe()
        self._log = tempfile.TemporaryFile()
        try:
            self._process, self.pid = isolation.launch(
                ["-m", "gesturecontrol.vision.isolated_worker", "stream", self.mode],
                child_in, child_out, self._log.fileno())
        except BaseException:
            os.close(to_child)
            os.close(from_child)
            self._log.close()
            raise
        finally:
            os.close(child_in)
            os.close(child_out)
        self._send = os.fdopen(to_child, "wb")
        self._receive = os.fdopen(from_child, "rb")
        self._closed = False
        ready = self._exchange(None, timeout_s=90)
        if not ready.get("network_blocked") or ready.get("running_mode") != self.mode:
            self._fail(f"the worker did not prove isolation: {ready}")

    def _exchange(self, message: bytes | None, timeout_s: float | None = None) -> dict:
        """Send one request and wait for its reply, ending a hung worker."""
        watchdog = threading.Timer(timeout_s or self._timeout, self._kill)
        watchdog.start()
        try:
            if message is not None:
                self._send.write(message)
                self._send.flush()
            while line := self._receive.readline():
                if line.startswith(b"{"):
                    return json.loads(line)
        except (OSError, ValueError) as error:
            self._fail(f"lost contact with the worker: {error}")
        finally:
            watchdog.cancel()
        self._fail("the worker stopped")

    def _kill(self) -> None:
        isolation.terminate(self.pid)

    def _fail(self, reason: str):
        self._log.seek(0)
        log = self._log.read().decode(errors="replace")[-1500:]
        self.close()
        raise isolation.IsolationError(f"Isolated inference failed: {reason}\n{log}")

    def _detect(self, image_bgr: np.ndarray, extra: dict) -> list[DetectedHand]:
        if self._closed:
            raise isolation.IsolationError("The isolated landmarker is closed.")
        if (not isinstance(image_bgr, np.ndarray) or image_bgr.dtype != np.uint8
                or image_bgr.ndim != 3 or image_bgr.shape[2] != 3 or 0 in image_bgr.shape):
            raise HandLandmarkerError("Expected a non-empty uint8 BGR image.")
        height, width = image_bgr.shape[:2]
        header = {"width": width, "height": height, **extra}
        start = time.perf_counter()
        reply = self._exchange(json.dumps(header).encode() + b"\n" + image_bgr.tobytes())
        if "error" in reply:
            raise HandLandmarkerError(reply["error"])
        self.round_trip_ms.append((time.perf_counter() - start) * 1000)
        self.last_inference_ms = reply["ms"]
        self.worker_ms.append(reply["ms"])
        return [_to_hand(hand) for hand in reply["hands"]]

    def verify_network_blocked(self) -> bool:
        return self._exchange(b'{"probe": true}\n').get("network_blocked") is True

    def close(self) -> None:
        """Closing the pipe makes the worker exit."""
        if self._closed:
            return
        self._closed = True
        try:
            self._send.close()
        except OSError:
            pass
        self.exit_code = isolation.wait(self._process, 15)
        self._receive.close()
        self._log.seek(0)
        self.blocked_uploads = self._log.read().count(b"Failed to send to clearcut")
        self._log.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        self.close()


class IsolatedVideoLandmarker(_IsolatedLandmarker):
    """Ordered frames (webcam)."""

    mode = "VIDEO"

    def detect_for_video(self, image_bgr: np.ndarray, timestamp_ms: int) -> list[DetectedHand]:
        return self._detect(image_bgr, {"timestamp_ms": timestamp_ms})


class IsolatedImageLandmarker(_IsolatedLandmarker):
    """Independent pictures (dataset)."""

    mode = "IMAGE"

    def detect(self, image_bgr: np.ndarray) -> list[DetectedHand]:
        return self._detect(image_bgr, {})


def detect_isolated(requests: list[tuple[bytes, dict]], linger_s: float = 0,
                    timeout_s: float = 900) -> tuple[list[dict], str]:
    """requests: [(encoded image, options)]. Returns (one reply per request, log)."""
    # Temporary files are deleted automatically when closed.
    with tempfile.TemporaryFile() as inbox, tempfile.TemporaryFile() as outbox, \
            tempfile.TemporaryFile() as log:
        for data, options in requests:
            inbox.write(json.dumps({**options, "size": len(data)}).encode() + b"\n" + data)
        inbox.seek(0)
        process, _ = isolation.launch(
            ["-m", "gesturecontrol.vision.isolated_worker", str(linger_s)],
            inbox.fileno(), outbox.fileno(), log.fileno())
        code = isolation.wait(process, timeout_s)
        outbox.seek(0)
        log.seek(0)
        lines = [json.loads(x) for x in outbox.read().decode().splitlines() if x.startswith("{")]
        text = log.read().decode(errors="replace")
    if code or not lines or not lines[0].get("network_blocked") or len(lines) != len(requests) + 1:
        raise isolation.IsolationError(
            f"Isolated inference failed (exit {code}): {lines[:1]} {text[-1500:]}")
    for reply in lines[1:]:
        for i, hand in enumerate(reply.get("hands", [])):
            reply["hands"][i] = _to_hand(hand)
    return lines[1:], text
