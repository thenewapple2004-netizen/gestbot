"""Timing of the isolated pipeline on seeded synthetic frames (no camera, no data).

The frames are random noise, so they contain no hands: this measures the
palm-detection path only. Normalization is timed on synthetic landmarks.
"""

from __future__ import annotations

import json
import time

import numpy as np

from gesturecontrol.features import normalization
from gesturecontrol.features.synthetic import as_landmarks, hand
from gesturecontrol.vision.config import REPOSITORY
from gesturecontrol.vision.isolated_client import (IsolatedImageLandmarker,
                                                   IsolatedVideoLandmarker)
from gesturecontrol.vision.pipeline import summarize

OUTPUT = REPOSITORY / "artifacts" / "results" / "isolated_benchmark.json"
SEED, WARMUP, FRAMES, REPEATS = 20261210, 30, 300, 3


def run(mode: str, images) -> dict:
    cls = IsolatedVideoLandmarker if mode == "VIDEO" else IsolatedImageLandmarker
    with cls() as landmarker:
        for number in range(WARMUP + FRAMES):
            image = images[number % len(images)]
            if mode == "VIDEO":
                landmarker.detect_for_video(image, 33 * number)
            else:
                landmarker.detect(image)
        inner = landmarker.worker_ms[WARMUP:]
        overhead = [a - b for a, b in zip(landmarker.round_trip_ms[WARMUP:], inner)]
        return {"inference": summarize(inner), "ipc_overhead": summarize(overhead)}


def main() -> None:
    rng = np.random.default_rng(SEED)
    images = [rng.integers(0, 256, (480, 640, 3), np.uint8) for _ in range(10)]
    report = {"seed": SEED, "frames": FRAMES, "warmup": WARMUP, "resolution": [640, 480]}
    for mode in ("VIDEO", "IMAGE"):
        report[mode] = [run(mode, images) for _ in range(REPEATS)]

    landmarks = as_landmarks(hand(), 640, 480)
    times = []
    for _ in range(5000):
        start = time.perf_counter()
        normalization.feature_vector(landmarks, 640, 480)
        times.append((time.perf_counter() - start) * 1000)
    report["normalization_per_hand"] = {
        "samples": len(times), "median_ms": round(float(np.median(times)), 4),
        "p95_ms": round(float(np.percentile(times, 95)), 4)}
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    for mode in ("VIDEO", "IMAGE"):
        for number, item in enumerate(report[mode], 1):
            print(mode, number, "inference", item["inference"], "ipc", item["ipc_overhead"])
    print("normalization", report["normalization_per_hand"])


if __name__ == "__main__":
    main()
