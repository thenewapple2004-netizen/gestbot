import itertools

import numpy as np
import pandas as pd
import pytest

from gesturecontrol.evaluation import benchmark, geometry, sampling
from gesturecontrol.vision.hand_landmarker import DetectedHand

LIMITS = (0.3, 0.5, 0.1)
SETTINGS = {"match_min_iou": 0.3, "match_min_containment": 0.5, "ambiguity_margin": 0.1,
            "crop_paddings": {"crop_pad25": 0.25}, "bootstrap_samples": 50, "seed": 1}


def points_in(box, count=21):
    """Landmarks that fill a [x, y, w, h] box exactly."""
    x, y, w, h = box
    t = np.linspace(0, 1, count)
    return np.stack([x + w * t, y + h * t[::-1]], axis=1)


def manifest(images=120):
    rows = []
    for i in range(images):
        for h in range(1 + i % 2):
            size = [15, 25, 40, 90][(i + h) % 4]
            rows.append({"instance_id": f"img{i:03d}_{h}", "image_id": f"img{i:03d}",
                         "label": "no_gesture" if h else ["call", "fist"][i // 2 % 2],
                         "status": "include" if i else "review", "split_group": f"G{i // 3:03d}",
                         "width_px": size, "height_px": size + 5})
    return pd.DataFrame(rows)


def test_size_bands_do_not_overlap():
    assert [sampling.size_band(v) for v in (19.9, 20, 31.9, 32, 47.9, 48)] == [
        "<20", "20-<32", "20-<32", "32-<48", "32-<48", ">=48"]


def test_sampling_is_reproducible_stays_in_pool_and_keeps_whole_images():
    hands = sampling.eligible_hands(manifest())
    pool = sampling.development_pool(hands, 0.5, 7)
    first = sampling.stratified_sample(hands, 30, 3, pool, 7)
    second = sampling.stratified_sample(
        sampling.eligible_hands(manifest().sample(frac=1, random_state=3)), 30, 3, pool, 7)
    assert first["instance_id"].tolist() == second["instance_id"].tolist()
    assert set(first["split_group"]) <= pool
    assert "img000" not in set(first["image_id"])  # not status include
    assert len(first) == len(hands[hands["image_id"].isin(first["image_id"])])
    assert first["is_seed"].sum() == 30


def test_allocation_gives_a_floor_and_never_exceeds_availability():
    available = pd.Series({"<20": 2, "20-<32": 10, ">=48": 100})
    take = sampling.allocate(available, 30, 5)
    assert sum(take.values()) == 30 and take["<20"] == 2 and take["20-<32"] >= 5
    assert sum(sampling.allocate(available, 500, 5).values()) == 112


def test_landmark_box_containment_and_iou():
    points = points_in([10, 20, 30, 40])
    assert geometry.landmark_box(points) == [10, 20, 30, 40]
    assert geometry.containment(points, [10, 20, 30, 40]) == 1.0
    assert geometry.containment(points, [100, 100, 5, 5]) == 0.0
    assert geometry.iou([0, 0, 10, 10], [5, 0, 10, 10]) == pytest.approx(1 / 3)


def test_two_detections_are_matched_one_to_one_in_any_order():
    boxes = [[0, 0, 50, 50], [100, 0, 50, 50]]
    detections = [points_in(boxes[1]), points_in(boxes[0])]
    pairs, ambiguous, unmatched, _ = geometry.match(detections, boxes, *LIMITS)
    assert pairs == {0: 1, 1: 0} and not ambiguous and not unmatched


def test_one_detection_cannot_cover_two_hands_and_duplicates_are_unmatched():
    boxes = [[0, 0, 50, 50], [100, 0, 50, 50]]
    same = points_in(boxes[0])
    pairs, _, unmatched, _ = geometry.match([same, same], boxes, *LIMITS)
    assert list(pairs) == [0] and len(unmatched) == 1


def test_empty_and_ambiguous_results():
    box = [0, 0, 50, 50]
    assert geometry.match([], [box], *LIMITS)[0] == {}
    pairs, ambiguous, unmatched, _ = geometry.match([points_in(box)], [box, box], *LIMITS)
    assert pairs == {} and ambiguous == {0} and not unmatched


@pytest.mark.parametrize("padding,expected", [(0, (10, 20, 50, 60)), (0.25, (0, 10, 60, 70)),
                                              (0.5, (0, 0, 70, 80))])
def test_crop_is_padded_and_clipped(padding, expected):
    assert geometry.crop_region([10, 20, 40, 40], padding, 100, 80) == expected


def test_square_padding_keeps_pixels_unchanged():
    image = np.full((40, 101, 3), 7, np.uint8)
    padded, (dx, dy) = geometry.square_pad(image)
    assert padded.shape == (101, 101, 3) and (dx, dy) == (0, 30)
    assert np.array_equal(padded[dy:dy + 40, dx:dx + 101], image)
    assert padded.sum() == image.sum()


def test_coordinates_map_back_through_padding_and_crop():
    original = np.array([[120.0, 75.0], [150.0, 90.0]])
    origin, pad, size = (100, 50), (0, 20), (80, 80)
    normalized = (original - origin + pad) / size
    landmarks = np.column_stack([normalized, np.zeros(2)])
    assert np.allclose(geometry.to_original(landmarks, size, pad, origin), original)


class FakeDetector:
    """Finds one hand filling the middle of whatever image it gets."""

    def __init__(self, fail=False, empty=False):
        self.fail, self.empty = fail, empty

    def detect(self, image):
        if self.fail:
            raise RuntimeError("boom")
        if self.empty:
            return []
        t = np.linspace(0.2, 0.8, 21)
        return [DetectedHand("Right", 0.9, np.stack([t, t, t], axis=1), None)]


def hand_table():
    return pd.DataFrame([{"instance_id": "a_0", "image_id": "a", "bbox_x": 0.2, "bbox_y": 0.2,
                          "bbox_w": 0.6, "bbox_h": 0.6}])


@pytest.mark.parametrize("detector,outcome", [(FakeDetector(), "matched"),
                                              (FakeDetector(empty=True), "no_detection"),
                                              (FakeDetector(fail=True), "error")])
def test_every_method_records_an_outcome(detector, outcome):
    rows, calls, _ = benchmark.benchmark_image(
        detector, np.zeros((100, 100, 3), np.uint8), hand_table(), SETTINGS,
        clock=itertools.count().__next__)
    full = {r["method"]: r["outcome"] for r in rows}
    assert set(full) == set(benchmark.method_names(SETTINGS["crop_paddings"]))
    assert full["full"] == outcome and len(calls) == len(rows)


def test_success_rate_paired_counts_and_reweighting():
    rows = pd.DataFrame({"instance_id": list("abcd") * 2, "method": ["full"] * 4 + ["crop"] * 4,
                         "matched": [True, True, False, False, True, False, True, False],
                         "label": ["x"] * 8, "size_band": ["<20", "<20", ">=48", ">=48"] * 2})
    assert benchmark.rates(rows, "label")["x"]["full"] == {"matched": 2, "total": 4, "rate": 0.5}
    assert benchmark.paired(rows, "full", "crop") == {
        "both": 1, "only_full": 1, "only_crop": 1, "neither": 1, "either_rate": 0.75}
    population = pd.DataFrame({"label": ["x"] * 4, "size_band": [">=48"] * 3 + ["<20"]})
    full = rows[rows["method"] == "full"]
    assert benchmark.weighted_rate(full, population) == pytest.approx(0.25)
