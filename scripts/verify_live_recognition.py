"""Check the live recognition path without a camera. Training and validation only.

1. Consistency: stored landmarks go through the live Recognizer and through the
   offline evaluation functions; the probabilities must be identical.
2. Replay timing: validation photographs are sent as VIDEO frames through the
   sandboxed MediaPipe worker and the whole pipeline. This is not a webcam test.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from gesturecontrol.dataset import splits
from gesturecontrol.features import normalization as nz
from gesturecontrol.models import experiments as ex
from gesturecontrol.models.recognizer import Recognizer, load_settings
from gesturecontrol.vision.config import REPOSITORY, load_config
from gesturecontrol.vision.hand_landmarker import DetectedHand
from gesturecontrol.vision.isolated_client import IsolatedVideoLandmarker
from gesturecontrol.vision.live_recognition import RecognitionPipeline
from gesturecontrol.vision.pipeline import HandPreviewSettings, summarize

FEATURES = REPOSITORY / "data/processed/landmarks"
SPLITS = REPOSITORY / "data/processed/splits"
OUTPUT = REPOSITORY / "artifacts/results/live/verification.json"
TRAIN_EVERY = 1  # all training images


def consistency(recognizer: Recognizer, name: str, current: dict, every: int = 1) -> dict:
    X, y, references = splits.load_partition(name, SPLITS, FEATURES, current)
    ids = references["instance_id"].to_numpy(str)
    rows = splits.read_csv_rows(SPLITS / splits.FILES[name], set(ids),
                                ["instance_id", "feature_row"]).set_index("instance_id")
    rows = rows.loc[ids, "feature_row"].astype(float).astype(int).to_numpy()
    archive = FEATURES / "landmarks.npz"
    if not (splits.read_rows(archive, "instance_id", rows).astype(str) == ids).all():
        raise splits.SplitError("Landmarks and features are not aligned")
    landmarks = splits.read_rows(archive, "landmarks", rows)
    ledger = splits.read_csv_rows(FEATURES / "ledger.csv", set(ids), [
        "instance_id", "handedness", "handedness_score", "image_width", "image_height",
        "image_id"]).set_index("instance_id").loc[ids]
    side = ledger["handedness"].to_numpy(str)
    offline = recognizer.model.predict_proba(ex.apply(X, side, recognizer.transform))

    images = pd.Series(np.arange(len(ids))).groupby(ledger["image_id"].to_numpy(str)).indices
    chosen = sorted(images)[::every]
    live = np.full_like(offline, np.nan)
    statuses = [None] * len(ids)
    for image in chosen:
        members = images[image]
        hands = [DetectedHand(side[i], float(ledger["handedness_score"].iloc[i]),
                              landmarks[i], None) for i in members]
        width = int(float(ledger["image_width"].iloc[members[0]]))
        height = int(float(ledger["image_height"].iloc[members[0]]))
        for i, result in zip(members, recognizer.recognize(hands, width, height)):
            live[i], statuses[i] = result.probabilities, result.status
    done = ~np.isnan(live[:, 0])
    classes = np.asarray(recognizer.classes)
    top = offline[done].max(axis=1)
    expected_uncertain = top < recognizer.threshold - 1e-12
    predicted = classes[live[done].argmax(axis=1)]
    return {
        "hands_compared": int(done.sum()), "images": len(chosen),
        "largest_probability_difference": float(np.abs(live[done] - offline[done]).max()),
        "label_mismatches": int((predicted != classes[offline[done].argmax(axis=1)]).sum()),
        "rejection_mismatches": int((expected_uncertain != (np.array(
            [s for s in statuses if s]) == "uncertain")).sum()),
        "accuracy_without_rejection": float((predicted == y[done]).mean()),
        "uncertain_share": float(expected_uncertain.mean()),
    }


def replay_frames(count_per_kind: int = 40) -> list[np.ndarray]:
    """640x480 frames from validation images with one and two hands, plus blank ones."""
    ledger = splits.load_accounting("validation", SPLITS)
    manifest = splits.read_csv_rows(REPOSITORY / "data/processed/hand_manifest.csv",
                                    set(ledger["instance_id"]), ["instance_id", "image_path"])
    per_image = manifest.groupby("image_path").size()
    paths = []
    for hands in (1, 2):
        names = sorted(per_image[per_image == hands].index)
        paths += names[:: max(1, len(names) // count_per_kind)][:count_per_kind]
    raw = REPOSITORY / "data/raw"
    root = next(p for p in [raw, *sorted(raw.rglob("*"))] if p.is_dir() and (p / paths[0]).is_file())
    frames = []
    for path in paths:
        image = cv2.imread(str(root / path))
        scale = min(640 / image.shape[1], 480 / image.shape[0])
        small = cv2.resize(image, None, fx=scale, fy=scale)
        canvas = np.zeros((480, 640, 3), np.uint8)
        canvas[:small.shape[0], :small.shape[1]] = small
        frames += [canvas] * 5  # held still, so VIDEO mode tracks as on a webcam
    return frames + [np.zeros((480, 640, 3), np.uint8)] * 60


def replay(recognizer: Recognizer, frames: list[np.ndarray]) -> dict:
    settings = HandPreviewSettings(warmup_frames=30)
    start = time.perf_counter()
    with IsolatedVideoLandmarker() as landmarker:
        sandbox_seconds = time.perf_counter() - start
        pipeline = RecognitionPipeline(landmarker, recognizer, settings)
        for index in range(settings.warmup_frames):
            pipeline(frames[index % len(frames)], 0.0)
        for frame in frames:
            pipeline(frame, 0.0)
        blocked = landmarker.verify_network_blocked()
        stats = pipeline.statistics()
        skip = settings.warmup_frames
        worker = landmarker.worker_ms[skip:]
        overhead = [a - b for a, b in zip(landmarker.round_trip_ms[skip:], worker)]
    total = stats["frame_processing"]
    return {
        "source": "replayed validation photographs, not a webcam",
        "frames_measured": stats["frames_total"] - skip,
        "frames_by_hands_detected": stats["frames_by_hands_detected"],
        "sandbox_start_seconds": round(sandbox_seconds, 2),
        "mediapipe_in_worker": summarize(worker), "ipc_overhead": summarize(overhead),
        **stats["stages"], "total_processing": total,
        "frames_per_second_without_camera": round(1000 / total["mean_ms"], 1),
        "network_blocked_at_end": blocked, "worker_exit_code": landmarker.exit_code,
    }


def main() -> int:
    splits.block_sealed_test()
    spec, options = load_config()
    current = nz.feature_metadata(spec, options)
    settings = load_settings()
    loads = []
    for _ in range(5):
        start = time.perf_counter()
        recognizer = Recognizer(settings, current)
        loads.append((time.perf_counter() - start) * 1000)
    report = {
        "model": recognizer.stem, "model_sha256": settings["model_sha256"],
        "transform_fingerprint": settings["transform_fingerprint"],
        "classes": recognizer.classes, "threshold": recognizer.threshold,
        "classifier_load": summarize(loads),
        "consistency": {"validation": consistency(recognizer, "validation", current),
                        "train": consistency(recognizer, "train", current, TRAIN_EVERY)},
        "replay": replay(recognizer, replay_frames()),
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    ok = all(c["largest_probability_difference"] == 0 and not c["label_mismatches"]
             and not c["rejection_mismatches"] for c in report["consistency"].values())
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
