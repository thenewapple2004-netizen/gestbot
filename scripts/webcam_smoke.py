"""Bounded hardware check: open the camera, measure capture, release, reopen.

No window is opened and no image is saved. Only numbers are written to
artifacts/results/webcam_smoke.json. No MediaPipe processing takes place, so
these are capture rates, not recognition rates.
"""

from __future__ import annotations

import argparse
import json
import sys
import time

from gesturecontrol.vision.camera import BACKENDS, Camera, CameraError, load_camera_settings
from gesturecontrol.vision.config import REPOSITORY

OUTPUT = REPOSITORY / "artifacts" / "results" / "webcam_smoke.json"


def check(backend: str, camera_index: int | None, seconds: float) -> dict:
    settings = load_camera_settings(backend=backend, camera_index=camera_index)
    result = {"backend_requested": backend,
              "requested": {"width": settings.width, "height": settings.height, "fps": settings.fps}}
    try:
        with Camera(settings) as camera:
            result["open_seconds"] = round(camera.open_seconds, 2)
            result["reported"] = camera.reported_properties()
            for _ in range(10):  # let exposure settle before timing
                camera.read()
            frames, brightness = 0, 0.0
            start = time.perf_counter()
            while time.perf_counter() - start < seconds:
                frame = camera.read()
                if frame is not None:
                    frames += 1
                    brightness += float(frame.mean())
            elapsed = time.perf_counter() - start
            result.update(
                frame_size=list(camera.frame_size),
                frames=frames,
                measured_capture_fps=round(frames / elapsed, 1),
                mean_brightness=round(brightness / max(frames, 1), 1),
                failed_reads=camera.failed_reads,
                warnings=camera.warnings,
            )
        result["released"] = not camera.is_open
        with Camera(settings) as again:  # fails if the first release did not work
            result["reopened_after_release"] = again.read() is not None
    except CameraError as error:
        result["error"] = str(error)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int)
    parser.add_argument("--backends", nargs="+", choices=sorted(BACKENDS), default=["dshow", "msmf"])
    parser.add_argument("--seconds", type=float, default=5.0)
    args = parser.parse_args()
    if not 0 < args.seconds <= 60:
        parser.error("--seconds must be between 0 and 60")

    results = [check(backend, args.camera, args.seconds) for backend in args.backends]
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))
    return 0 if any("error" not in item for item in results) else 1


if __name__ == "__main__":
    sys.exit(main())
