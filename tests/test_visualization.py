"""Tests for the dataset figures, using a small synthetic manifest."""

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from gesturecontrol.dataset import visualization as viz


def hand(image, folder, label, user, status="include", flags="", size=50.0):
    return {
        "image_id": image, "image_path": f"{image}.jpg", "folder_gesture": folder,
        "label": label, "status": status, "flags": flags, "reasons": "",
        "participant_id": user, "split_group": f"G{user}",
        "bbox_x": 0.1, "bbox_y": 0.1, "bbox_w": 0.3, "bbox_h": 0.4,
        "width_px": size, "height_px": size * 2,
    }


@pytest.fixture
def manifest(tmp_path):
    frame = pd.DataFrame(
        [
            hand("a", "fist", "fist", "u1", size=10, flags="extremely_small;narrow_box"),
            hand("a", "fist", "no_gesture", "u1", size=25, flags="small_hand"),
            hand("b", "fist", "fist", "u2"),
            hand("c", "ok", "ok", "u1", size=40),
            hand("d", "ok", "no_gesture", "u3", status="review"),
        ]
    )
    frame["min_side_px"] = frame[["width_px", "height_px"]].min(axis=1)
    for name in "abcd":
        cv2.imwrite(str(tmp_path / f"{name}.jpg"), np.zeros((80, 60, 3), np.uint8))
    return frame


def test_chart_data_counts_only_included_hands(manifest):
    data = viz.chart_data(manifest)
    assert data["target_counts"] == {"fist": 2, "ok": 1}
    assert data["no_gesture_count"] == 1
    assert data["imbalance_ratio"] == 2
    assert (data["single_hand_images"], data["multiple_hand_images"]) == (2, 1)
    assert data["below_threshold"]["width_px"] == {"20": 1, "32": 2, "48": 3}
    assert data["images_per_participant_counts"] == {1: 1, 2: 1}
    assert (data["before"]["participants"], data["after"]["participants"]) == (3, 2)


def test_overlapping_flags_are_not_double_counted(manifest):
    data = viz.chart_data(manifest)
    assert sum(data["flag_counts"].values()) == 3
    assert data["hands_by_number_of_flags"] == {0: 2, 1: 1, 2: 1}


def test_reconcile_detects_a_mismatch(manifest):
    data = viz.chart_data(manifest)
    report = {"cleaning_summary": {
        "before": data["before"], "after": data["after"], "hand_status": data["hand_status"],
        "class_distribution": {"fist": {"after": 2}, "ok": {"after": 1}, "no_gesture": {"after": 1}},
    }}
    assert all(viz.reconcile(data, report).values())
    report["cleaning_summary"]["class_distribution"]["ok"]["after"] = 9
    assert viz.reconcile(data, report)["class_counts"] is False


def test_sample_selection_is_reproducible(manifest):
    first = viz.select_samples(manifest, seed=1)
    assert first == viz.select_samples(manifest.sample(frac=1, random_state=3), seed=1)
    assert len(first[0]) == 2
    assert first[1] == "a"  # the only included image with a gesture and no_gesture


def test_bar_lengths_match_the_data(manifest):
    data = viz.chart_data(manifest)
    figure = viz.plot_classes(data, include_no_gesture=True)
    assert [bar.get_width() for bar in figure.axes[0].patches] == [1, 2, 1]
    plt.close(figure)


def test_all_figures_are_created_and_closed(manifest, tmp_path):
    saved = viz.create_figures(manifest, viz.chart_data(manifest), tmp_path, tmp_path / "out")
    assert len([p for p in saved if p.suffix == ".png"]) == 12
    assert len([p for p in saved if p.suffix == ".pdf"]) == 10
    assert all(p.stat().st_size > 0 for p in saved)
    assert not plt.get_fignums()
    height, width = cv2.imread(str(tmp_path / "out" / "01_class_distribution_targets.png")).shape[:2]
    assert width > 1500  # about 7 inches at 300 DPI
