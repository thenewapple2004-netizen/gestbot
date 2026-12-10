import sqlite3

import cv2
import numpy as np
import pandas as pd
import pytest

from gesturecontrol.dataset import landmarks
from gesturecontrol.features.synthetic import as_landmarks, hand
from gesturecontrol.vision.config import REPOSITORY, load_config
from gesturecontrol.vision.hand_landmarker import DetectedHand, HandLandmarkerError
from gesturecontrol.vision.isolation import IsolationError

RULES = {"match_min_iou": 0.3, "match_min_containment": 0.5, "ambiguity_margin": 0.1}
WIDTH, HEIGHT = 640, 480
LEFT, RIGHT = (0.25, 0.7), (0.75, 0.7)


def box_around(wrist):
    points = as_landmarks(hand(), WIDTH, HEIGHT, wrist)[:, :2]
    low, high = points.min(axis=0), points.max(axis=0)
    return [low[0], low[1], high[0] - low[0], high[1] - low[1]]


def detected(wrist, side="Right"):
    return DetectedHand(side, 0.9, as_landmarks(hand(), WIDTH, HEIGHT, wrist).astype(np.float32),
                        None)


@pytest.fixture
def dataset(tmp_path):
    """Image a: two hands (labels differ from the folder). Images b, c: one hand."""
    rows = []
    for image_id, boxes in (("a", [("fist", LEFT), ("no_gesture", RIGHT)]),
                            ("b", [("peace", LEFT)]), ("c", [("ok", RIGHT)])):
        cv2.imwrite(str(tmp_path / f"{image_id}.png"), np.zeros((HEIGHT, WIDTH, 3), np.uint8))
        for number, (label, wrist) in enumerate(boxes):
            x, y, w, h = box_around(wrist)
            rows.append({
                "instance_id": f"{image_id}_{number}", "image_id": image_id,
                "image_path": f"{image_id}.png", "hand_index": number, "label": label,
                "hand_role": "no_gesture" if label == "no_gesture" else "target",
                "bbox_x": x, "bbox_y": y, "bbox_w": w, "bbox_h": h,
                "image_width": WIDTH, "image_height": HEIGHT, "width_px": w * WIDTH,
                "height_px": h * HEIGHT, "participant_id": f"p_{image_id}",
                "split_group": f"G{image_id}", "flags": "", "status": "include"})
    return tmp_path, pd.DataFrame(rows)


class Fake:
    """Returns the hands listed per call; "die"/"fail" raise."""

    def __init__(self, script, log):
        self.script, self.log = script, log

    def detect(self, image):
        step = self.script.pop(0)
        if step == "die":
            raise IsolationError("worker gone")
        if step == "fail":
            raise HandLandmarkerError("bad image")
        return step

    def __exit__(self, *exc_info):
        self.log.append("closed")


def run(tmp_path, dataset, script, image_ids=None, fingerprints=None):
    root, manifest = dataset
    database = landmarks.open_checkpoint(tmp_path / "out/checkpoint.sqlite",
                                         fingerprints or {"model": "1"})
    log = []
    result = landmarks.extract(database, root, manifest, RULES,
                               lambda: Fake(script, log), image_ids, report=lambda _: None)
    return database, result, log


def rows_of(database):
    return dict(database.execute("SELECT instance_id, status FROM hands"))


def test_hands_are_matched_by_position_not_detection_order(tmp_path, dataset):
    database, _, _ = run(tmp_path, dataset,
                         [[detected(RIGHT, "Right"), detected(LEFT, "Left")]], ["a"])
    sides = dict(database.execute("SELECT instance_id, handedness FROM hands"))
    assert sides == {"a_0": "Left", "a_1": "Right"}


def test_failures_are_recorded_with_reasons(tmp_path, dataset):
    database, _, _ = run(tmp_path, dataset, [[detected(LEFT)], [], "fail"])
    reasons = dict(database.execute("SELECT instance_id, status || ':' || reason FROM hands"))
    assert reasons["a_0"] == "ok:"
    assert reasons["a_1"] == "not_detected:other_hand_only"
    assert reasons["b_0"] == "not_detected:no_detection"
    assert reasons["c_0"].startswith("error:inference_failed")


def test_degenerate_landmarks_are_invalid_not_features(tmp_path, dataset):
    flat = DetectedHand("Left", 0.9, np.full((21, 3), 0.25, np.float32), None)
    root, manifest = dataset
    manifest.loc[manifest["image_id"] == "b", ["bbox_x", "bbox_y", "bbox_w", "bbox_h"]] = [
        0.2499, 0.2499, 0.0002, 0.0002]

    class AlwaysMatch(Fake):
        pass

    database = landmarks.open_checkpoint(tmp_path / "x.sqlite", {})
    rules = {**RULES, "match_min_iou": -1, "match_min_containment": -1}
    landmarks.extract(database, root, manifest, rules, lambda: AlwaysMatch([[flat]], []),
                      ["b"], report=lambda _: None)
    row = database.execute("SELECT status, reason, features FROM hands").fetchone()
    assert row[0] == "invalid" and "Degenerate" in row[1] and row[2] is None


def test_missing_and_resized_files_are_errors(tmp_path, dataset):
    root, manifest = dataset
    (root / "b.png").unlink()
    manifest.loc[manifest["image_id"] == "c", "image_width"] = 100
    database, _, _ = run(tmp_path, (root, manifest), [], ["b", "c"])
    reasons = dict(database.execute("SELECT instance_id, reason FROM hands"))
    assert reasons["b_0"].startswith("unreadable")
    assert reasons["c_0"] == "size_differs_from_manifest"


def test_interrupted_run_resumes_without_duplicates(tmp_path, dataset):
    with pytest.raises(KeyboardInterrupt):
        class Interrupt(Fake):
            def detect(self, image):
                if not self.script:
                    raise KeyboardInterrupt
                return super().detect(image)

        root, manifest = dataset
        database = landmarks.open_checkpoint(tmp_path / "out/checkpoint.sqlite", {"model": "1"})
        landmarks.extract(database, root, manifest, RULES, lambda: Interrupt([[]], []),
                          report=lambda _: None)
    database.close()
    database, result, _ = run(tmp_path, dataset, [[], []])
    assert result["processed"] == 2 and len(rows_of(database)) == 4
    _, again, _ = run(tmp_path, dataset, [])
    assert again["processed"] == 0
    with pytest.raises(sqlite3.IntegrityError):
        landmarks.save(database, {"image_id": "b", "error": ""}, [])


def test_changed_fingerprint_is_rejected(tmp_path, dataset):
    run(tmp_path, dataset, [[]], ["b"])[0].close()
    with pytest.raises(landmarks.CheckpointMismatchError, match="model"):
        run(tmp_path, dataset, [], fingerprints={"model": "2"})


def test_dead_worker_is_replaced_once_then_extraction_stops(tmp_path, dataset):
    database, result, log = run(tmp_path, dataset, ["die", [detected(LEFT)]], ["b"])
    assert result["restarts"] == 1 and rows_of(database) == {"b_0": "ok"} and len(log) == 2
    with pytest.raises(landmarks.ExtractionStopped):
        run(tmp_path, dataset, ["die", "die"], ["c"])
    assert "c_0" not in rows_of(database)


def test_no_isolation_means_no_processing_and_no_fallback(tmp_path, dataset):
    root, manifest = dataset
    database = landmarks.open_checkpoint(tmp_path / "x.sqlite", {})

    def refuse():
        raise IsolationError("network is not blocked")

    with pytest.raises(IsolationError):
        landmarks.extract(database, root, manifest, RULES, refuse, report=lambda _: None)
    assert rows_of(database) == {}
    script = (REPOSITORY / "scripts/extract_landmarks.py").read_text(encoding="utf-8")
    assert "IsolatedImageLandmarker" in script and "HandLandmarker(" not in script


def test_export_aligns_features_labels_and_counts(tmp_path, dataset):
    root, manifest = dataset
    database, _, _ = run(tmp_path, dataset,
                         [[detected(RIGHT), detected(LEFT, "Left")], [], [detected(RIGHT)]])
    out = tmp_path / "out"
    summary = landmarks.export(database, out, manifest, {"Ga"},
                               {"features": {}, "fingerprints": {}})
    assert summary["hands_recorded"] == 4 and summary["hands_not_yet_processed"] == 0
    assert summary["status"]["ok"] == 3 and summary["status"]["not_detected"] == 1
    assert summary["feature_shape"] == [3, 63] and summary["ok_in_benchmark_groups"] == 2
    assert all(landmarks.verify(out, manifest, {"a", "b", "c"}).values())
    with np.load(out / "features.npz") as saved:
        assert saved["labels"].tolist() == ["fist", "no_gesture", "ok"]
    metadata = pd.read_csv(out / "metadata.csv")
    assert metadata["instance_id"].tolist() == ["a_0", "a_1", "c_0"]
    assert len(pd.read_csv(out / "failures.csv")) == 1
    assert not landmarks.verify(out, manifest, {"a", "b"})["every_expected_hand_recorded_once"]


def test_fingerprints_cover_data_model_and_matching(tmp_path):
    spec, options = load_config()
    path = tmp_path / "manifest.csv"
    path.write_text("x")
    first = landmarks.run_fingerprints(path, spec, options, RULES)
    path.write_text("y")
    assert landmarks.run_fingerprints(path, spec, options, RULES) != first
    other = landmarks.run_fingerprints(path, spec, options, {**RULES, "match_min_iou": 0.4})
    assert other["matching"] != first["matching"]
