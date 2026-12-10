"""Tests for the quality rules, using a tiny synthetic dataset."""

import json
import shutil

import cv2
import numpy as np
import pandas as pd
import pytest

from gesturecontrol.dataset import quality

USER_A, USER_B = "a" * 64, "b" * 64
BOX = [0.2, 0.2, 0.4, 0.4]


def record(labels, boxes, user=USER_A):
    return {"labels": labels, "bboxes": boxes, "user_id": user}


@pytest.mark.parametrize(
    "box, expected",
    [
        (BOX, []),
        ([0.5, 0.9, 0.1, 0.100002], []),  # rounding only
        ([0.5, 0.9, 0.1, 0.101], ["box_outside_image"]),
        ([0.1, 0.1, 0.0, 0.1], ["non_positive_size"]),
        ([0.1, 0.1, float("nan"), 0.1], ["malformed_box"]),
        ([0.1, 0.1, 0.1], ["malformed_box"]),
        (None, ["missing_box"]),
    ],
)
def test_check_box(box, expected):
    assert quality.check_box(box) == expected


def test_check_record():
    assert quality.check_record(record(["fist"], [BOX])) == []
    assert quality.check_record(None) == ["no_annotation"]
    assert "box_label_count_mismatch" in quality.check_record(record(["fist"], [BOX, BOX]))
    assert quality.check_record(record(["fist"], [BOX], user="xyz")) == ["invalid_user_id"]
    assert quality.check_record(record(["fist"], [BOX], user="")) == ["missing_user_id"]


def test_small_and_clipped_hands_are_flagged():
    assert quality.hand_flags(BOX, 400, 400) == []
    flags = quality.hand_flags([0.0, 0.5, 0.02, 0.02], 400, 400)
    assert {"extremely_small", "narrow_box", "short_box", "possibly_clipped"} <= set(flags)


@pytest.fixture
def assessed(tmp_path):
    rng = np.random.default_rng(0)
    folder = tmp_path / "hagrid_30k" / "train_val_fist"
    folder.mkdir(parents=True)
    names = ["good", "two_hands", "mismatch", "copy_a", "copy_b", "conflict_a", "conflict_b", "orphan"]
    for name in names:
        cv2.imwrite(str(folder / f"{name}.jpg"), rng.integers(0, 256, (100, 100, 3), np.uint8))
    shutil.copy(folder / "copy_a.jpg", folder / "copy_b.jpg")
    shutil.copy(folder / "conflict_a.jpg", folder / "conflict_b.jpg")
    (folder / "empty.jpg").write_bytes(b"")
    (folder / "broken.jpg").write_bytes(b"\xff\xd8 nonsense \xff\xd9")
    fist = record(["fist"], [BOX])
    records = {
        "good": fist,
        "two_hands": record(["fist", "no_gesture"], [BOX, [0.7, 0.7, 0.1, 0.1]]),
        "mismatch": record(["no_gesture"], [BOX]),
        "copy_a": fist,
        "copy_b": fist,
        "conflict_a": fist,
        "conflict_b": record(["fist"], [BOX], user=USER_B),
        "empty": fist,
        "broken": fist,
    }
    (tmp_path / "ann_train_val").mkdir()
    (tmp_path / "ann_train_val" / "fist.json").write_text(json.dumps(records))
    return quality.assess(tmp_path)


def status_of(images, name):
    return images.set_index("image_id").loc[name, ["status", "reasons"]].tolist()


def test_statuses(assessed):
    images, _, _ = assessed
    assert status_of(images, "good") == ["include", ""]
    assert status_of(images, "orphan") == ["exclude", "no_annotation"]
    assert status_of(images, "empty") == ["exclude", "empty_file"]
    assert status_of(images, "broken") == ["exclude", "decode_failed"]
    assert status_of(images, "mismatch") == ["review", "folder_label_mismatch"]


def test_duplicates(assessed):
    images, _, extra = assessed
    assert status_of(images, "copy_a")[0] == "include"
    assert status_of(images, "copy_b") == ["exclude", "exact_duplicate_copy"]
    assert status_of(images, "conflict_a") == ["review", "conflicting_duplicate"]
    assert status_of(images, "conflict_b") == ["review", "conflicting_duplicate"]
    assert extra["exact_duplicate_file_groups"] == 2


def test_hands_are_independent_and_leak_safe(assessed):
    _, hands, _ = assessed
    two = hands[hands["image_id"] == "two_hands"]
    assert two["hand_role"].tolist() == ["target", "no_gesture"]
    assert two["status"].tolist() == ["include", "include"]
    assert two["split_group"].nunique() == 1
    # USER_A and USER_B share an identical file, so they must share a group.
    assert hands["split_group"].dropna().nunique() == 1


def test_reviewed_links_merge_participants():
    images = pd.DataFrame(
        {"image_id": ["a", "b", "c"], "participant_id": ["u1", "u2", "u3"], "sha256": ["1", "2", "3"]}
    )
    groups = quality.split_groups(images, links=[["a", "b"]])
    assert groups["u1"] == groups["u2"] != groups["u3"]


def test_links_apply_transitively():
    images = pd.DataFrame(
        {"image_id": list("abcde"), "participant_id": ["u1", "u2", "u2", "u3", "u4"],
         "sha256": list("12345")}
    )
    # u1-u2 and u2-u3 must put u1 and u3 together.
    groups = quality.split_groups(images, links=[["a", "b"], ["c", "d"]])
    assert groups["u1"] == groups["u2"] == groups["u3"] != groups["u4"]


def test_cleaning_summary_reconciles(assessed):
    images, hands, _ = assessed
    summary = quality.cleaning_summary(images, hands)
    assert all(summary["reconciliation"].values())
    assert sum(summary["hand_status"].values()) == summary["before"]["hand_instances"]
    assert summary["after"]["hand_instances"] == summary["hand_status"]["include"]
    flagged = summary["included_hands_with_any_flag"] + summary["included_hands_without_flags"]
    assert flagged == summary["hand_status"]["include"]
