"""Tests for the dataset statistics, using a tiny synthetic dataset."""

import json

import cv2
import numpy as np
import pandas as pd
import pytest

from gesturecontrol.dataset import analysis as da


def record(user, labels, boxes, hand="right", conf=1.0):
    return {"user_id": user, "labels": labels, "bboxes": boxes,
            "leading_hand": hand, "leading_conf": conf}


GOOD = [0.1, 0.2, 0.5, 0.25]


@pytest.fixture
def dataset(tmp_path):
    annotations = {
        "fist": {
            "a": record("u1", ["fist", "no_gesture"], [GOOD, GOOD]),
            "b": record("u1", ["no_gesture"], [[0.9, 0.9, 0.5, 0.1]], hand="left"),
            "not_downloaded": record("u9", ["fist"], [GOOD]),
        },
        "ok": {"c": record("u1", ["ok"], [GOOD]), "d": record("u2", ["ok"], [GOOD])},
    }
    images = {"fist": ["a", "b"], "ok": ["c", "d", "e", "broken"]}  # e has no annotation
    (tmp_path / "ann_train_val").mkdir()
    for gesture, records in annotations.items():
        (tmp_path / "ann_train_val" / f"{gesture}.json").write_text(json.dumps(records))
    for gesture, ids in images.items():
        folder = tmp_path / "hagrid_30k" / f"train_val_{gesture}"
        folder.mkdir(parents=True)
        for image_id in ids:
            if image_id == "broken":
                (folder / "broken.jpg").write_bytes(b"not an image")
            else:
                cv2.imwrite(str(folder / f"{image_id}.jpg"), np.zeros((200, 100, 3), np.uint8))
    return da.load_dataset(tmp_path)


def test_only_downloaded_images_are_included(dataset):
    images, hands, info = dataset
    assert len(images) == 6
    assert images["matched"].sum() == 4
    assert info["annotation_records"] == 5
    assert "not_downloaded" not in set(images["image_id"])
    assert len(hands) == 5


def test_class_distribution_separates_folders_and_labels(dataset):
    images, hands, info = dataset
    table = da.class_distribution(images, hands, info["gestures"])
    assert table.loc["fist", "images_in_folder"] == 2
    assert table.loc["fist", "hand_instances"] == 1
    assert table.loc["no_gesture", "images_in_folder"] == 0
    assert table.loc["no_gesture", "hand_instances"] == 2
    assert table.loc["ok", "pct_of_target_hands"] == pytest.approx(200 / 3)
    assert table["pct_of_all_hands"].sum() == pytest.approx(100)


def test_size_statistics():
    stats = da.size_statistics(pd.Series({"a": 10, "b": 20, "c": 30}))
    assert (stats["min_class"], stats["max_class"]) == ("a", "c")
    assert (stats["mean"], stats["median"], stats["std"]) == (20, 20, 10)
    assert stats["imbalance_ratio"] == 3


def test_participants_are_counted_and_anonymised(dataset):
    images, hands, _ = dataset
    people = da.participant_summary(images, hands)
    assert list(people.index) == ["P00001", "P00002"]
    assert people.loc["P00001", ["images", "gesture_classes", "hand_instances"]].tolist() == [3, 2, 4]
    per_class = da.participants_per_class(images)
    assert per_class.loc["ok", "participants"] == 2
    assert per_class.loc["fist", "largest_participant_share_pct"] == 100


def test_box_measures_use_pixel_sizes_and_flag_overflow(dataset):
    _, hands, _ = dataset
    first = hands[(hands["image_id"] == "a") & (hands["hand_index"] == 0)].iloc[0]
    assert (first["width_px"], first["height_px"]) == (50, 50)  # image is 100 x 200
    assert first["aspect_px"] == 1
    assert first["area_norm"] == pytest.approx(0.125)
    assert hands.loc[~hands["box_valid"], "image_id"].tolist() == ["b"]
    stats = da.bounding_box_statistics(hands)
    assert stats.query("label == 'ALL' and measure == 'bbox_w'")["count"].item() == 4


def test_quality_checks(dataset):
    images, hands, info = dataset
    checks = da.quality_checks(images, hands, info, info["gestures"])
    assert checks["unreadable_images"] == 1
    assert checks["images_without_annotation"] == 2
    assert checks["images_missing_their_folder_gesture"] == 1
    assert checks["invalid_boxes"] == 1
    assert checks["box_label_count_mismatches"] == 0
    assert checks["unexpected_labels"] == 0
