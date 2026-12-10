"""Live hand landmark preview with MediaPipe in a no-network sandbox.

This process captures and displays; it never loads MediaPipe. No images or video
are recorded. If the sandbox fails, the preview stops.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import subprocess
import sys
import threading
import time

from gesturecontrol.vision.camera import BACKENDS, Camera, CameraError, load_camera_settings
from gesturecontrol.features import normalization
from gesturecontrol.vision.config import REPOSITORY
from gesturecontrol.vision.hand_landmarker import HandLandmarkerError
from gesturecontrol.vision.isolated_client import IsolatedVideoLandmarker
from gesturecontrol.vision.isolation import IsolationError
from gesturecontrol.vision.pipeline import HandPipeline, load_preview_settings, summarize
from gesturecontrol.vision.preview import PreviewError, run_preview

OUTPUT = REPOSITORY / "artifacts" / "results" / "hand_preview_stats.json"


def watch_sockets(pid: int, stop: threading.Event, seen: list) -> None:
    """Every 10 s, ask Windows which network connections the worker owns."""
    while True:
        table = subprocess.run(["netstat", "-ano"], capture_output=True, text=True).stdout
        seen.append([line.split() for line in table.splitlines()
                     if line.split()[-1:] == [str(pid)]])
        if stop.wait(10):
            return


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, dest="camera_index")
    parser.add_argument("--backend", choices=sorted(BACKENDS))
    parser.add_argument("--mirror", action=argparse.BooleanOptionalAction, dest="mirror_preview")
    parser.add_argument("--numbers", action=argparse.BooleanOptionalAction, help="number the landmarks")
    parser.add_argument("--max-seconds", type=float, help="close automatically after this long")
    args = vars(parser.parse_args())
    max_seconds, numbers = args.pop("max_seconds"), args.pop("numbers")

    try:
        settings = load_preview_settings()
        if numbers is not None:
            settings = dataclasses.replace(settings, show_landmark_numbers=numbers)
        camera_settings = load_camera_settings(**args)

        start = time.perf_counter()
        # One sandboxed VIDEO-mode model for the whole session.
        with IsolatedVideoLandmarker() as landmarker:
            model_seconds = time.perf_counter() - start
            with Camera(camera_settings) as camera:
                for warning in camera.warnings:
                    print(f"WARNING: {warning}")
                print(f"Sandboxed model ready in {model_seconds:.2f} s (network blocked), "
                      f"camera in {camera.open_seconds:.2f} s")
                print("Press Q or Esc in the preview window to quit.")
                pipeline = HandPipeline(landmarker, settings, camera_settings.mirror_preview,
                                        camera_settings.camera_index)
                features = {"valid": 0, "invalid": 0}

                def render(frame, fps):
                    display = pipeline(frame, fps)
                    # Check that live landmarks pass through the shared normalization.
                    for hand in pipeline.hands:
                        try:
                            normalization.hand_features(hand, frame.shape[1], frame.shape[0])
                            features["valid"] += 1
                        except normalization.InvalidLandmarksError:
                            features["invalid"] += 1
                    return display

                stop, sockets = threading.Event(), []
                watcher = threading.Thread(
                    target=watch_sockets, args=(landmarker.pid, stop, sockets), daemon=True)
                watcher.start()
                try:
                    result = run_preview(camera, max_seconds, render=render)
                finally:
                    stop.set()
                    watcher.join()
                blocked_at_end = landmarker.verify_network_blocked()
                skip = settings.warmup_frames
                report = {
                    "inference_location": "AppContainer sandbox, frames over unnamed pipes",
                    "model_start_seconds": round(model_seconds, 2),
                    "camera_init_seconds": round(camera.open_seconds, 2),
                    "resolution": list(camera.frame_size),
                    "exit_reason": result["exit_reason"],
                    "run_seconds": round(result["seconds"], 1),
                    "failed_frame_reads": camera.failed_reads,
                    **pipeline.statistics(),
                    "worker_inference": summarize(landmarker.worker_ms[skip:]),
                    "pipe_overhead": summarize([a - b for a, b in zip(
                        landmarker.round_trip_ms[skip:], landmarker.worker_ms[skip:])]),
                    "feature_vectors": features,
                    "network_blocked_at_end": blocked_at_end,
                    "socket_checks": len(sockets),
                    "worker_network_connections_seen": sum(len(s) for s in sockets),
                }
        report["worker_exit_code"] = landmarker.exit_code
        report["blocked_upload_attempts_logged"] = landmarker.blocked_uploads
    except (CameraError, PreviewError, HandLandmarkerError, IsolationError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
