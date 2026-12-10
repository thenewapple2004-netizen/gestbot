"""Cleaned manifest -> normalized hand features, resumable.

One SQLite file is both the checkpoint and the ledger. Each image is committed
in one transaction, so an interrupted run loses at most the image in progress,
and the hand's instance_id is a primary key, so no hand can be recorded twice.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import sqlite3
import time
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from gesturecontrol.evaluation import geometry
from gesturecontrol.features import normalization as nz
from gesturecontrol.vision.hand_landmarker import HandLandmarkerError
from gesturecontrol.vision.isolation import IsolationError

STATUSES = ("ok", "not_detected", "ambiguous", "invalid", "error")
MAX_CONSECUTIVE_FAILURES = 5
SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS images (
    image_id TEXT PRIMARY KEY, sha256 TEXT, detections INTEGER, unmatched INTEGER,
    ambiguous INTEGER, inference_ms REAL, error TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS hands (
    instance_id TEXT PRIMARY KEY, image_id TEXT NOT NULL, status TEXT NOT NULL,
    reason TEXT NOT NULL, handedness TEXT, handedness_score REAL, palm_px REAL,
    iou REAL, features BLOB, landmarks BLOB, world BLOB);
"""


class CheckpointMismatchError(Exception):
    pass


class ExtractionStopped(Exception):
    """Too many failures in a row; the finished work is kept."""


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run_fingerprints(manifest_path: Path, spec, options, rules: dict) -> dict:
    """Everything that must be unchanged for results to be mixed."""
    features = nz.feature_metadata(spec, options)
    return {
        "manifest_sha256": sha256_file(manifest_path),
        "schema_fingerprint": features["schema_fingerprint"],
        "extraction_fingerprint": features["extraction_fingerprint"],
        "matching": json.dumps({k: rules[k] for k in (
            "match_min_iou", "match_min_containment", "ambiguity_margin")}, sort_keys=True),
        "input": "IMAGE mode, full original image, no padding, no crop recovery",
        "mediapipe": importlib.metadata.version("mediapipe"),
    }


def open_checkpoint(path: Path, fingerprints: dict) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    database = sqlite3.connect(path)
    database.executescript(SCHEMA)
    stored = dict(database.execute("SELECT key, value FROM meta"))
    if not stored:
        with database:
            database.executemany("INSERT INTO meta VALUES (?, ?)", fingerprints.items())
    elif stored != fingerprints:
        changed = sorted(k for k in set(stored) | set(fingerprints)
                         if stored.get(k) != fingerprints.get(k))
        database.close()
        raise CheckpointMismatchError(
            f"{path} was made with a different {', '.join(changed)}. "
            "Keep it, and start a new output folder for the new settings.")
    return database


def done_images(database) -> set[str]:
    return {row[0] for row in database.execute("SELECT image_id FROM images")}


def process_image(detector, root: Path, hands: pd.DataFrame, rules: dict) -> tuple[dict, list]:
    """One image. `hands` are ALL its annotated rows, so matching sees every box.

    Returns the image record and one record per hand with status "include".
    IsolationError (the worker is gone) is left to the caller.
    """
    first = hands.iloc[0]
    image_record = {"image_id": first["image_id"], "sha256": None, "detections": None,
                    "unmatched": None, "ambiguous": None, "inference_ms": None, "error": ""}
    wanted = [(b, row) for b, row in enumerate(hands.itertuples()) if row.status == "include"]

    def failed(reason: str):
        image_record["error"] = reason
        return image_record, [_hand(row, "error", reason) for _, row in wanted]

    path = Path(root) / first["image_path"]
    try:
        image_record["sha256"] = sha256_file(path)
    except OSError as error:
        return failed(f"unreadable: {error.strerror}")
    image = cv2.imread(str(path))
    if image is None:
        return failed("decode_failed")
    height, width = image.shape[:2]
    if (height, width) != (int(first["image_height"]), int(first["image_width"])):
        return failed("size_differs_from_manifest")
    try:
        found = detector.detect(image)
    except HandLandmarkerError as error:
        return failed(f"inference_failed: {error}")

    annotated = hands.dropna(subset=["bbox_x"])
    boxes = [[r.bbox_x * width, r.bbox_y * height, r.bbox_w * width, r.bbox_h * height]
             for r in annotated.itertuples()]
    position = {instance: n for n, instance in enumerate(annotated["instance_id"])}
    points = [geometry.to_original(h.landmarks, (width, height)) for h in found]
    pairs, ambiguous, unmatched, scores = geometry.match(
        points, boxes, rules["match_min_iou"], rules["match_min_containment"],
        rules["ambiguity_margin"])
    image_record.update(detections=len(found), unmatched=len(unmatched),
                        ambiguous=len(ambiguous),
                        inference_ms=getattr(detector, "last_inference_ms", None))

    records = []
    for _, row in wanted:
        box = position.get(row.instance_id)
        if box is None:
            records.append(_hand(row, "error", "no_annotated_box"))
            continue
        outcome = geometry.hand_outcome(box, pairs, ambiguous, len(points), scores)
        if outcome != "matched":
            status = "ambiguous" if outcome == "ambiguous" else "not_detected"
            records.append(_hand(row, status, outcome))
            continue
        hand = found[pairs[box]]
        record = _hand(row, "ok", "")
        record.update(handedness=hand.handedness, handedness_score=hand.handedness_score,
                      iou=scores[box, pairs[box]][0],
                      landmarks=np.asarray(hand.landmarks, np.float32).tobytes(),
                      world=None if hand.world_landmarks is None
                      else np.asarray(hand.world_landmarks, np.float32).tobytes())
        try:
            features = nz.hand_features(hand, width, height)
        except nz.InvalidLandmarksError as error:
            record.update(status="invalid", reason=str(error))
        else:
            record.update(features=features.values.tobytes(), palm_px=features.palm_size_px)
        records.append(record)
    return image_record, records


def _hand(row, status: str, reason: str) -> dict:
    return {"instance_id": row.instance_id, "image_id": row.image_id, "status": status,
            "reason": reason, "handedness": None, "handedness_score": None, "palm_px": None,
            "iou": None, "features": None, "landmarks": None, "world": None}


def save(database, image_record: dict, hand_records: list) -> None:
    """All or nothing. A repeated image or hand raises sqlite3.IntegrityError."""
    with database:
        for table, records in (("images", [image_record]), ("hands", hand_records)):
            for record in records:
                columns = ", ".join(record)
                marks = ", ".join("?" * len(record))
                database.execute(f"INSERT INTO {table} ({columns}) VALUES ({marks})",
                                 list(record.values()))


def extract(database, root: Path, manifest: pd.DataFrame, rules: dict,
            detector_factory: Callable, image_ids: list[str] | None = None,
            progress_every: int = 500, report: Callable[[str], None] = print,
            clock: Callable[[], float] = time.perf_counter) -> dict:
    """Process the included images that have no record yet.

    detector_factory() must give a context-managed object with detect(image).
    A dead worker is replaced and the same image tried once more. Isolation that
    cannot be established raises at start and nothing else is used instead.
    """
    wanted = sorted(set(manifest.loc[manifest["status"] == "include", "image_id"]))
    if image_ids is not None:
        wanted = sorted(set(wanted) & set(image_ids))
    done = done_images(database)
    todo = [i for i in wanted if i not in done]
    report(f"{len(wanted)} images selected, {len(wanted) - len(todo)} already done, "
           f"{len(todo)} to process")
    if not todo:
        return {"processed": 0, "seconds": 0.0, "images_per_second": None, "restarts": 0}
    groups = dict(tuple(manifest[manifest["image_id"].isin(todo)]
                        .sort_values(["image_id", "hand_index"]).groupby("image_id")))
    start, restarts, failures, ok, failed = clock(), 0, 0, 0, 0
    detector = detector_factory()
    try:
        for number, image_id in enumerate(todo, 1):
            try:
                image_record, hand_records = process_image(detector, root, groups[image_id], rules)
            except IsolationError as error:
                report(f"Worker failed on image {number}: restarting it")
                detector.__exit__(None, None, None)
                restarts += 1
                detector = detector_factory()
                try:
                    image_record, hand_records = process_image(
                        detector, root, groups[image_id], rules)
                except IsolationError:
                    raise ExtractionStopped(
                        f"The worker failed twice on one image: {error}") from error
            save(database, image_record, hand_records)
            failures = failures + 1 if image_record["error"] else 0
            if failures >= MAX_CONSECUTIVE_FAILURES:
                raise ExtractionStopped(
                    f"{failures} images failed in a row, last: {image_record['error']}")
            ok += sum(r["status"] == "ok" for r in hand_records)
            failed += sum(r["status"] != "ok" for r in hand_records)
            if number % progress_every == 0 or number == len(todo):
                elapsed = clock() - start
                rate = number / elapsed if elapsed > 0 else 0.0
                left = (len(todo) - number) / rate / 60 if rate else 0.0
                report(f"{number}/{len(todo)} images | hands ok {ok}, failed {failed} | "
                       f"{elapsed / 60:.1f} min, {rate:.1f} images/s, about {left:.1f} min left")
    finally:
        detector.__exit__(None, None, None)
    seconds = clock() - start
    return {"processed": len(todo), "seconds": round(seconds, 1),
            "images_per_second": round(len(todo) / seconds, 2) if seconds > 0 else None,
            "restarts": restarts}


def export(database, folder: Path, manifest: pd.DataFrame, reserved_groups: set[str],
           metadata_info: dict) -> dict:
    """Write feature matrix, labels, metadata, ledger and summary from the checkpoint."""
    hands = pd.read_sql_query("SELECT * FROM hands ORDER BY instance_id", database)
    images = pd.read_sql_query("SELECT * FROM images", database)
    columns = ["instance_id", "image_id", "image_path", "hand_index", "label", "hand_role",
               "participant_id", "split_group", "flags", "image_width", "image_height",
               "width_px", "height_px"]
    ledger = hands.drop(columns=["features", "landmarks", "world", "image_id"]).merge(
        manifest[columns], on="instance_id", validate="one_to_one")
    ledger["in_benchmark_group"] = ledger["split_group"].isin(reserved_groups)
    ok = ledger[ledger["status"] == "ok"].reset_index(drop=True)
    blobs = hands.set_index("instance_id").loc[ok["instance_id"]]

    def stack(column, shape):
        missing = np.full(shape, np.nan, np.float32)
        arrays = [missing if b is None else np.frombuffer(b, np.float32).reshape(shape)
                  for b in blobs[column]]
        return np.stack(arrays) if arrays else np.empty((0, *shape), np.float32)

    features = stack("features", (63,))
    nz.validate_features(features)
    folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        folder / "features.npz", features=features, labels=ok["label"].to_numpy(str),
        instance_id=ok["instance_id"].to_numpy(str),
        feature_names=np.array(nz.FEATURE_NAMES), schema=json.dumps(metadata_info["features"]))
    np.savez_compressed(
        folder / "landmarks.npz", instance_id=ok["instance_id"].to_numpy(str),
        landmarks=stack("landmarks", (21, 3)), world_landmarks=stack("world", (21, 3)))
    ok.drop(columns=["status", "reason"]).to_csv(folder / "metadata.csv", index=False)
    ledger.to_csv(folder / "ledger.csv", index=False)
    ledger[ledger["status"] != "ok"].to_csv(folder / "failures.csv", index=False)

    included = manifest[manifest["status"] == "include"]
    by_label = ledger.groupby("label")["status"].agg(
        total="size", ok=lambda s: int((s == "ok").sum()))
    summary = {
        "hands_included_in_manifest": len(included),
        "hands_recorded": len(ledger),
        "hands_not_yet_processed": len(included) - len(ledger),
        "images_processed": len(images),
        "images_with_error": int((images["error"] != "").sum()),
        "status": {s: int((ledger["status"] == s).sum()) for s in STATUSES},
        "reasons": ledger.loc[ledger["status"] != "ok", "reason"].value_counts().to_dict(),
        "unmatched_detections": int(images["unmatched"].sum()),
        "ambiguous_detections": int(images["ambiguous"].sum()),
        "by_label": {label: {"total": int(r.total), "ok": int(r.ok),
                             "rate": round(r.ok / r.total, 4)}
                     for label, r in by_label.iterrows()},
        "handedness": ok["handedness"].value_counts().to_dict(),
        "ok_in_benchmark_groups": int(ok["in_benchmark_group"].sum()),
        "split_groups_with_features": int(ok["split_group"].nunique()),
        "feature_shape": list(features.shape), "dtype": str(features.dtype),
        "storage_bytes": {p.name: p.stat().st_size for p in sorted(folder.iterdir())
                          if p.is_file()},
    }
    (folder / "metadata.json").write_text(json.dumps(metadata_info, indent=2), encoding="utf-8")
    (folder / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def verify(folder: Path, manifest: pd.DataFrame, expected_images: set[str]) -> dict[str, bool]:
    """Read the written files back and check that they agree with each other."""
    with np.load(folder / "features.npz") as saved:
        features, labels = saved["features"], saved["labels"]
        ids = saved["instance_id"]
    metadata = pd.read_csv(folder / "metadata.csv", low_memory=False)
    ledger = pd.read_csv(folder / "ledger.csv", low_memory=False)
    included = manifest[(manifest["status"] == "include")
                        & manifest["image_id"].isin(expected_images)]
    truth = included.set_index("instance_id")
    shaped = features.reshape(-1, 21, 3)
    palms = np.linalg.norm(shaped[:, list(nz.KNUCKLES)], axis=2).mean(axis=1)
    return {
        "every_expected_hand_recorded_once": (
            ledger["instance_id"].is_unique
            and set(ledger["instance_id"]) == set(included["instance_id"])),
        "statuses_known_and_failures_have_reasons": bool(
            ledger["status"].isin(STATUSES).all()
            and ledger.loc[ledger["status"] != "ok", "reason"].notna().all()),
        "rows_aligned": (len(features) == len(labels) == len(metadata)
                         and list(ids) == metadata["instance_id"].tolist()
                         and set(ids) == set(ledger.loc[ledger["status"] == "ok", "instance_id"])),
        # reindex: an unexpected hand fails the check instead of raising
        "labels_match_manifest": bool(len(ids) == len(labels) and (
            truth["label"].reindex(ids).fillna("").to_numpy(str) == labels).all()),
        "features_float32_63_finite": bool(
            features.dtype == np.float32 and features.shape[1:] == (63,)
            and np.isfinite(features).all()),
        "wrist_is_origin": bool((shaped[:, 0] == 0).all()),
        "palm_size_is_one": bool(np.allclose(palms, 1.0, atol=1e-5)),
    }
