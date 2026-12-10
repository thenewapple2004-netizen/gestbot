"""Live gesture recognition from the webcam. No robot commands; nothing is recorded.

    python scripts/live_recognition.py            # free preview
    python scripts/live_recognition.py --test     # guided trials you confirm

MediaPipe runs in the no-network sandbox; the classifier runs here on the
landmarks it returns. Only numbers and labels are saved, under
artifacts/results/live/ (private).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import threading
import time
from datetime import datetime, timezone

import numpy as np

from gesturecontrol.dataset import splits
from gesturecontrol.features import normalization as nz
from gesturecontrol.models import random_forest as rf
from gesturecontrol.models.recognizer import Recognizer, load_settings
from gesturecontrol.vision.camera import BACKENDS, Camera, CameraError, load_camera_settings
from gesturecontrol.vision.config import REPOSITORY, load_config
from gesturecontrol.vision.guided import HOW, GuidedSession, build_plan, summarize_trials
from gesturecontrol.vision.hand_landmarker import HandLandmarkerError
from gesturecontrol.vision.isolated_client import IsolatedVideoLandmarker
from gesturecontrol.vision.isolation import IsolationError
from gesturecontrol.vision.live_recognition import RecognitionPipeline
from gesturecontrol.vision.netcheck import watch_sockets
from gesturecontrol.vision.pipeline import load_preview_settings, summarize
from gesturecontrol.vision.preview import PreviewError, run_preview

FEATURES = REPOSITORY / "data/processed/landmarks"
SPLITS = REPOSITORY / "data/processed/splits"
OUTPUT = REPOSITORY / "artifacts/results/live"


def reference_poses(current: dict) -> dict:
    """Median pose per (label, predicted hand) of the TRAINING hands, to show the tester."""
    X, y, references = splits.load_partition("train", SPLITS, FEATURES, current)
    ids = references["instance_id"].to_numpy(str)
    ledger = splits.read_csv_rows(FEATURES / "ledger.csv", set(ids),
                                  ["instance_id", "handedness"]).set_index("instance_id")
    side = ledger.loc[ids, "handedness"].to_numpy(str)
    return {(label, hand): np.median(X[(y == label) & (side == hand)], axis=0).reshape(21, 3)
            for label in HOW for hand in ("Left", "Right")}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--test", action="store_true", help="guided trials")
    parser.add_argument("--hands", choices=("both", "right", "left"), default="both")
    parser.add_argument("--only", nargs="+", choices=sorted(HOW), help="test only these gestures")
    parser.add_argument("--camera", type=int, dest="camera_index")
    parser.add_argument("--backend", choices=sorted(BACKENDS))
    parser.add_argument("--max-seconds", type=float, help="close automatically after this long")
    args = vars(parser.parse_args())
    test, hands, only = args.pop("test"), args.pop("hands"), args.pop("only")
    max_seconds = args.pop("max_seconds")

    splits.block_sealed_test()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    try:
        spec, options = load_config()
        current = nz.feature_metadata(spec, options)
        settings = load_settings()
        start = time.perf_counter()
        recognizer = Recognizer(settings, current)  # refuses before the camera opens
        classifier_seconds = time.perf_counter() - start
        session = None
        if test:
            sides = ("Right", "Left") if hands == "both" else (hands.title(),)

            def save(results):
                OUTPUT.mkdir(parents=True, exist_ok=True)
                (OUTPUT / f"guided_{stamp}.json").write_text(json.dumps({
                    "model": recognizer.stem, "threshold": recognizer.threshold,
                    "record_seconds": settings["record_seconds"],
                    "summary": summarize_trials(results), "trials": results},
                    indent=2), encoding="utf-8")

            session = GuidedSession(build_plan(sides, only), reference_poses(current),
                                    settings["countdown_seconds"], settings["record_seconds"],
                                    save)
        preview = load_preview_settings()
        camera_settings = load_camera_settings(**args)

        start = time.perf_counter()
        with IsolatedVideoLandmarker() as landmarker:
            sandbox_seconds = time.perf_counter() - start
            with Camera(camera_settings) as camera:
                for warning in camera.warnings:
                    print(f"WARNING: {warning}")
                print(f"{recognizer.stem} loaded in {classifier_seconds:.2f} s, sandbox ready in "
                      f"{sandbox_seconds:.2f} s. Press Q or Esc in the window to quit.", flush=True)
                if session:
                    session.mirror = camera_settings.mirror_preview
                pipeline = RecognitionPipeline(
                    landmarker, recognizer, preview, camera_settings.mirror_preview,
                    camera_settings.camera_index, session)
                stop, sockets = threading.Event(), []
                watcher = threading.Thread(
                    target=watch_sockets, args=(landmarker.pid, stop, sockets), daemon=True)
                watcher.start()
                try:
                    result = run_preview(camera, max_seconds, render=pipeline,
                                         on_key=session.key if session else None)
                finally:
                    stop.set()
                    watcher.join()
                skip = preview.warmup_frames
                report = {
                    "model": recognizer.stem, "threshold": recognizer.threshold,
                    "classifier_load_seconds": round(classifier_seconds, 2),
                    "sandbox_start_seconds": round(sandbox_seconds, 2),
                    "camera_init_seconds": round(camera.open_seconds, 2),
                    "resolution": list(camera.frame_size),
                    "exit_reason": result["exit_reason"],
                    "run_seconds": round(result["seconds"], 1),
                    "failed_frame_reads": camera.failed_reads,
                    **pipeline.statistics(),
                    "camera_read": summarize(result["camera_read_ms"][skip:]),
                    "window_show_and_keys": summarize(result["window_ms"][skip:]),
                    "worker_inference": summarize(landmarker.worker_ms[skip:]),
                    "pipe_overhead": summarize([a - b for a, b in zip(
                        landmarker.round_trip_ms[skip:], landmarker.worker_ms[skip:])]),
                    "network_blocked_at_end": landmarker.verify_network_blocked(),
                    "socket_checks": len(sockets),
                    "worker_network_connections_seen": sum(len(s) for s in sockets),
                }
            report["camera_released"] = not camera.is_open
        report["worker_exit_code"] = landmarker.exit_code
    except (CameraError, PreviewError, HandLandmarkerError, IsolationError, rf.ModelError,
            splits.SplitError, nz.SchemaMismatchError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1

    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / f"run_{stamp}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    if session:
        print(json.dumps(summarize_trials(session.results), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
