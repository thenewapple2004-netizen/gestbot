"""Smoke test: run the model on an empty image and a few included dataset images.

This shows that inference works. It is NOT a measurement of accuracy or of
detection performance: the sample is tiny and detections are not matched to the
annotated boxes.
"""

from __future__ import annotations

import json
import sys
import time

import cv2
import numpy as np
import pandas as pd

from gesturecontrol.vision.config import REPOSITORY, load_config
from gesturecontrol.vision.hand_landmarker import HandLandmarkerError
from gesturecontrol.vision.isolated_client import IsolatedImageLandmarker
from gesturecontrol.vision.isolation import IsolationError
from gesturecontrol.vision.model_assets import ModelAssetError

DATASET = REPOSITORY / "data" / "raw" / "hagrid" / "hagrid-sample-30k-384p"
MANIFEST = REPOSITORY / "data" / "processed" / "hand_manifest.csv"
OUTPUT = REPOSITORY / "artifacts" / "results" / "hand_landmarker_smoke.json"
SEED = 42


def select_images(manifest: pd.DataFrame, seed: int = SEED) -> list[tuple[str, str, int]]:
    """Return (group, image_path, annotated hands) for a small reproducible sample."""
    kept = manifest[manifest["status"] == "include"]
    shorter = kept[["width_px", "height_px"]].min(axis=1)
    per_image = kept.assign(shorter=shorter).groupby("image_path").agg(
        hands=("label", "size"), smallest=("shorter", "min")
    )
    pools = {
        "large_single_hand": (per_image.query("hands == 1 and smallest >= 150"), 4),
        "multiple_hands": (per_image.query("hands >= 2 and smallest >= 48"), 3),
        "random": (per_image, 3),
    }
    rng = np.random.default_rng(seed)
    sample = []
    for group, (pool, count) in pools.items():
        chosen = rng.choice(sorted(pool.index), size=count, replace=False)
        sample += [(group, str(path), int(per_image.loc[path, "hands"])) for path in chosen]
    return sample


def run_one(landmarker, image: np.ndarray) -> dict:
    start = time.perf_counter()
    hands = landmarker.detect(image)
    elapsed = (time.perf_counter() - start) * 1000
    return {
        "width": image.shape[1],
        "height": image.shape[0],
        "milliseconds": round(elapsed, 1),
        "detected_hands": len(hands),
        "hands": [
            {
                "handedness": hand.handedness,
                "handedness_score": round(hand.handedness_score, 3),
                "landmarks_shape": list(hand.landmarks.shape),
                "world_landmarks_shape": None
                if hand.world_landmarks is None
                else list(hand.world_landmarks.shape),
                "wrist_normalized": [round(float(v), 4) for v in hand.landmarks[0]],
                "wrist_world_m": None
                if hand.world_landmarks is None
                else [round(float(v), 4) for v in hand.world_landmarks[0]],
            }
            for hand in hands
        ],
    }


def main() -> int:
    spec, _ = load_config()
    try:
        start = time.perf_counter()
        landmarker = IsolatedImageLandmarker()
        load_ms = (time.perf_counter() - start) * 1000
        with landmarker:
            results = [{"group": "empty_synthetic", "image": "black 640x480", "annotated_hands": 0,
                        **run_one(landmarker, np.zeros((480, 640, 3), np.uint8))}]
            for group, path, annotated in select_images(pd.read_csv(MANIFEST, low_memory=False)):
                image = cv2.imread(str(DATASET / path))
                results.append({"group": group, "image": path, "annotated_hands": annotated,
                                **run_one(landmarker, image)})
    except (HandLandmarkerError, IsolationError, ModelAssetError, FileNotFoundError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1

    print(f"Model loaded in {load_ms:.0f} ms (CPU, IMAGE mode)")
    for number, item in enumerate(results):
        found = ", ".join(f"{h['handedness']} {h['handedness_score']}" for h in item["hands"])
        print(f"{number:2d} {item['group']:18} {item['width']}x{item['height']} "
              f"annotated={item['annotated_hands']} detected={item['detected_hands']} "
              f"{item['milliseconds']:7.1f} ms  {found}")
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(
        json.dumps({"model_sha256": spec.sha256, "seed": SEED, "load_ms": round(load_ms, 1),
                    "results": results}, indent=2),
        encoding="utf-8",
    )
    if results[0]["detected_hands"] != 0:
        print("FAIL: a hand was reported in an empty image.", file=sys.stderr)
        return 1
    if not any(item["detected_hands"] for item in results[1:]):
        print("FAIL: no hand detected in any sample image.", file=sys.stderr)
        return 1
    print(f"Smoke test passed. Details: {OUTPUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
