"""Where does the time per frame go? No training, no test data, nothing recorded.

    python scripts/benchmark_live.py              # classifier and replayed frames
    python scripts/benchmark_live.py --camera     # also time camera reads and the window

1. Classifier alone, on stored validation landmarks: scikit-learn's predict_proba
   ("before") against the direct tree sum ("after"), one and two hands, called
   back to back and with a pause between calls as in the live loop.
2. Whole pipeline on replayed validation photographs through the sandboxed
   MediaPipe worker, three variants in rotating order: no classifier, before, after.
3. With --camera: camera read and window refresh times without any inference.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict

import cv2
import numpy as np

from gesturecontrol.dataset import splits
from gesturecontrol.features import geometry_features as gf
from gesturecontrol.features import normalization as nz
from gesturecontrol.models import experiments as ex
from gesturecontrol.models.recognizer import Recognizer, load_settings
from gesturecontrol.utils.resources import memory_mb, process_usage, system_times
from gesturecontrol.vision.camera import Camera, load_camera_settings
from gesturecontrol.vision.config import REPOSITORY, load_config
from gesturecontrol.vision.drawing import draw_hands
from gesturecontrol.vision.hand_landmarker import DetectedHand
from gesturecontrol.vision.isolated_client import IsolatedVideoLandmarker
from gesturecontrol.vision.live_recognition import RecognitionPipeline
from gesturecontrol.vision.pipeline import HandPipeline, HandPreviewSettings, summarize
from gesturecontrol.vision.preview import draw_overlay, make_display_frame
from verify_live_recognition import FEATURES, SPLITS, replay_frames

OUTPUT = REPOSITORY / "artifacts/results/live/benchmark.json"
VARIANTS = ("no_classifier", "before", "after")
WARMUP = 30


def timed(function, *arguments) -> float:
    start = time.perf_counter()
    function(*arguments)
    return (time.perf_counter() - start) * 1000


def classifier_alone(recognizer: Recognizer, current: dict, repeats: int = 300) -> dict:
    X, _, _ = splits.load_partition("validation", SPLITS, FEATURES, current)
    rng = np.random.default_rng(0)
    result = {}
    for hands in (1, 2):
        for pause_ms in (0, 30):
            samples = defaultdict(list)
            for _ in range(repeats):
                rows = X[rng.choice(len(X), hands, replace=False)]
                side = rng.choice(["Left", "Right"], hands)
                inputs = ex.apply(rows, side, recognizer.transform)
                methods = [("before", recognizer.model.predict_proba),
                           ("after", recognizer.predict_proba)]
                for name, method in methods[:: 1 if rng.random() < 0.5 else -1]:
                    time.sleep(pause_ms / 1000)
                    samples[name].append(timed(method, inputs))
                samples["geometry_33"].append(timed(gf.geometry_features, rows))
                samples["all_96_inputs"].append(timed(ex.apply, rows, side, recognizer.transform))
            result[f"{hands}_hand_pause_{pause_ms}ms"] = {
                name: summarize(values) for name, values in samples.items()}
    return result


def drawing_parts(repeats: int = 500) -> dict:
    frame = np.random.default_rng(0).integers(0, 255, (480, 640, 3), np.uint8)
    points = np.random.default_rng(1).uniform(0.3, 0.7, (21, 3)).astype(np.float32)
    hand = DetectedHand("Right", 0.9, points, None)
    display = make_display_frame(frame, True)
    parts = {
        "mirror_frame": lambda: make_display_frame(frame, True),
        "one_skeleton": lambda: draw_hands(display, [hand], True),
        "four_text_lines": lambda: draw_overlay(display, ["Gestro recognition"] * 4),
        "frame_to_bytes": frame.tobytes,
    }
    return {name: summarize([timed(f) for _ in range(repeats)]) for name, f in parts.items()}


def run_variant(variant: str, recognizer: Recognizer, frames: list) -> tuple[list, dict]:
    """One sandbox start per run, so every variant sees the same tracking history."""
    settings = HandPreviewSettings(warmup_frames=0)
    if variant == "before":
        recognizer.predict_proba = recognizer.model.predict_proba
    records = []
    try:
        with IsolatedVideoLandmarker() as landmarker:
            pipeline = (HandPipeline(landmarker, settings) if variant == "no_classifier"
                        else RecognitionPipeline(landmarker, recognizer, settings))
            for index in range(WARMUP):
                pipeline(frames[index * 7 % len(frames)], 0.0)
            worker_before = process_usage(landmarker.pid)
            parent_before, busy_before = time.process_time(), system_times()
            start = time.perf_counter()
            for frame in frames:
                total = timed(pipeline, frame, 0.0)
                inference = pipeline._inference[-1][1]
                record = {"hands": len(pipeline.hands), "total": total,
                          "mediapipe_worker": landmarker.worker_ms[-1],
                          "ipc": landmarker.round_trip_ms[-1] - landmarker.worker_ms[-1],
                          "after_inference": total - inference}
                if variant != "no_classifier":
                    record["drawing"] = pipeline._stages["drawing_ms"][-1]
                    record.update((pipeline.recognizer.last_timing or {})
                                  if pipeline.hands else {})
                records.append(record)
            wall = time.perf_counter() - start
            worker_after = process_usage(landmarker.pid)
            parent_cpu = time.process_time() - parent_before
            busy_after = system_times()
            blocked = landmarker.verify_network_blocked()
    finally:
        recognizer.__dict__.pop("predict_proba", None)
    worker_cpu = (None if worker_after["cpu_seconds"] is None
                  else worker_after["cpu_seconds"] - worker_before["cpu_seconds"])
    usage = {
        "wall_seconds": wall, "parent_cpu_cores": parent_cpu / wall,
        "worker_cpu_cores": None if worker_cpu is None else worker_cpu / wall,
        "computer_busy_percent": 100 * (busy_after[0] - busy_before[0])
        / (busy_after[1] - busy_before[1]),
        "parent_memory_mb": memory_mb()["current"], "worker_memory_mb": worker_after["memory_mb"],
        "network_blocked": blocked, "worker_exit_code": landmarker.exit_code,
    }
    return records, usage


def replay(recognizer: Recognizer, rounds: int) -> dict:
    frames = replay_frames()
    frames = frames[-60:] + frames[:-60]  # blank frames first
    records, usage = defaultdict(list), defaultdict(list)
    for number in range(rounds):
        for step in range(len(VARIANTS)):
            variant = VARIANTS[(number + step) % len(VARIANTS)]
            rows, used = run_variant(variant, recognizer, frames)
            records[variant] += rows
            usage[variant].append(used)
            print(f"round {number + 1}: {variant} done in {used['wall_seconds']:.0f} s", flush=True)
    report = {}
    for variant in VARIANTS:
        groups = {"all": records[variant]}
        for count in (0, 1, 2):
            groups[f"{count}_hands"] = [r for r in records[variant] if r["hands"] == count]
        report[variant] = {}
        for name, rows in groups.items():
            stages = {key: summarize([r[key] for r in rows if key in r])
                      for key in sorted({k for r in rows for k in r} - {"hands"})}
            stages["frames_per_second"] = (round(1000 / stages["total"]["mean_ms"], 1)
                                           if rows else None)
            report[variant][name] = stages
        report[variant]["usage"] = {
            key: (all(u[key] for u in usage[variant]) if key == "network_blocked" else
                  [u[key] for u in usage[variant]] if key == "worker_exit_code" else
                  None if any(u[key] is None for u in usage[variant]) else
                  round(float(np.mean([u[key] for u in usage[variant]])), 2))
            for key in usage[variant][0]}
    return report


def camera_only(frames: int = 300) -> dict:
    """Reads the webcam and shows it, with and without a pause standing for processing."""
    result = {}
    with Camera(load_camera_settings()) as camera:
        cv2.namedWindow("Gestro camera timing")
        try:
            for pause_ms in (0, 50):
                read, window = [], []
                for index in range(frames):
                    start = time.perf_counter()
                    frame = camera.read()
                    got = time.perf_counter()
                    if frame is not None:
                        cv2.imshow("Gestro camera timing", make_display_frame(frame, True))
                    cv2.waitKey(1)
                    shown = time.perf_counter()
                    if index >= WARMUP:
                        read.append((got - start) * 1000)
                        window.append((shown - got) * 1000)
                    time.sleep(pause_ms / 1000)
                result[f"pause_{pause_ms}ms"] = {"camera_read": summarize(read),
                                                 "window_show_and_keys": summarize(window)}
        finally:
            cv2.destroyAllWindows()
    result["camera_released"] = not camera.is_open
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--camera", action="store_true")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--label", default="benchmark", help="name of the output file")
    args = parser.parse_args()
    splits.block_sealed_test()
    current = nz.feature_metadata(*load_config())
    recognizer = Recognizer(load_settings(), current)
    report = {
        "model": recognizer.stem, "n_jobs": recognizer.model.n_jobs,
        "trees": len(recognizer.model.estimators_), "logical_processors": cv2.getNumberOfCPUs(),
        "opencv_threads": cv2.getNumThreads(),
        "classifier_alone": classifier_alone(recognizer, current),
        "drawing_parts": drawing_parts(),
        "replay": replay(recognizer, args.rounds),
    }
    if args.camera:
        report["camera_only"] = camera_only()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.with_name(f"{args.label}.json").write_text(json.dumps(report, indent=2),
                                                      encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
