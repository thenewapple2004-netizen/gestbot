"""VIDEO mode, drawing and the live pipeline, with synthetic data and fakes."""

import dataclasses

import cv2
import numpy as np
import pytest

from gesturecontrol.vision import drawing
from gesturecontrol.vision import hand_landmarker as hl
from gesturecontrol.vision.config import load_config
from gesturecontrol.vision.pipeline import (
    HandPipeline,
    HandPreviewSettings,
    load_preview_settings,
    summarize,
)

FRAME = np.zeros((480, 640, 3), np.uint8)


def hand(x=0.25, y=0.5, side="Right"):
    points = np.zeros((21, 3), np.float32)
    points[:, 0], points[:, 1] = x, y
    return hl.DetectedHand(side, 0.97, points, points.copy())


class FakeLandmarker:
    def __init__(self, results):
        self.results = list(results)
        self.timestamps, self.frames = [], []

    def detect_for_video(self, frame, timestamp_ms):
        self.timestamps.append(timestamp_ms)
        self.frames.append(frame)
        result = self.results.pop(0)
        if isinstance(result, Exception):
            raise result
        return result


def make_pipeline(results, clock=lambda: 0.0, **settings):
    settings = {"warmup_frames": 0, **settings}
    return HandPipeline(FakeLandmarker(results), HandPreviewSettings(**settings), clock=clock)


@pytest.mark.parametrize("count", [0, 1, 2])
def test_zero_one_and_two_hands(count):
    pipeline = make_pipeline([[hand(), hand(0.75, side="Left")][:count]])
    display = pipeline(FRAME.copy(), 30.0)
    assert len(pipeline.hands) == count
    assert pipeline.statistics()["frames_by_hands_detected"] == {str(count): 1}
    assert display.shape == FRAME.shape


def test_model_gets_the_original_frame_and_it_is_not_modified():
    frame = FRAME.copy()
    frame[:, :320] = 90
    original = frame.copy()
    pipeline = make_pipeline([[hand()]])
    display = pipeline(frame, 30.0)
    assert pipeline._landmarker.frames[0] is frame  # not a mirrored copy
    assert np.array_equal(frame, original)
    assert not np.array_equal(display, original)


def test_results_are_never_carried_over():
    pipeline = make_pipeline([[hand()], [], [hand()], hl.HandLandmarkerError("boom")])
    pipeline(FRAME.copy(), 30)
    pipeline(FRAME.copy(), 30)
    assert pipeline.hands == []
    pipeline(FRAME.copy(), 30)
    pipeline(FRAME.copy(), 30)
    assert pipeline.hands == [] and pipeline.inference_failures == 1


def test_repeated_inference_failures_stop_the_session():
    errors = [hl.HandLandmarkerError("boom")] * 3
    pipeline = make_pipeline(errors, max_consecutive_inference_failures=3)
    pipeline.process(FRAME)
    pipeline.process(FRAME)
    with pytest.raises(hl.HandLandmarkerError):
        pipeline.process(FRAME)


def test_timestamps_strictly_increase_even_if_the_clock_stands_still():
    pipeline = make_pipeline([[]] * 5, clock=lambda: 12.0)
    for _ in range(5):
        pipeline.process(FRAME)
    assert pipeline._landmarker.timestamps == [0, 1, 2, 3, 4]


def test_warmup_is_excluded_from_statistics():
    ticks = iter(np.arange(0, 100, 0.01))
    pipeline = make_pipeline([[]] * 10, clock=lambda: next(ticks), warmup_frames=4)
    for _ in range(10):
        pipeline(FRAME.copy(), 30)
    stats = pipeline.statistics()
    assert stats["frames_total"] == 10 and stats["inference"]["samples"] == 6


def test_summarize():
    assert summarize([]) is None
    result = summarize(range(1, 101))
    assert (result["mean_ms"], result["median_ms"], result["p95_ms"]) == (50.5, 50.5, 95.05)


def test_preview_settings():
    assert load_preview_settings().show_landmark_numbers is False
    with pytest.raises(ValueError):
        HandPreviewSettings(max_consecutive_inference_failures=0)


def test_pixel_conversion_and_mirroring_agree_with_cv2_flip():
    image = np.zeros((100, 200, 3), np.uint8)
    points = hand(0.25, 0.4).landmarks
    x, y = drawing.to_pixels(points, 200, 100, mirror=False)[0]
    assert (x, y) == (50, 40)
    image[y, x] = 255
    mirrored_x, mirrored_y = drawing.to_pixels(points, 200, 100, mirror=True)[0]
    assert cv2.flip(image, 1)[mirrored_y, mirrored_x, 0] == 255


def test_skeleton_connects_each_finger_in_order():
    links = {frozenset(pair) for pair in drawing.HAND_CONNECTIONS}
    assert len(links) == 21
    for base in (1, 5, 9, 13, 17):  # thumb to little finger: base -> tip
        for joint in range(base, base + 3):
            assert frozenset((joint, joint + 1)) in links
    palm = {frozenset(p) for p in [(0, 1), (0, 17), (5, 9), (9, 13), (13, 17)]}
    assert palm <= links
    assert {i for pair in drawing.HAND_CONNECTIONS for i in pair} == set(range(21))


def test_drawing_marks_the_mirrored_position_and_numbers_are_optional():
    plain = drawing.draw_hands(FRAME.copy(), [hand(0.2, 0.5)], mirror=True)
    assert plain[240, 640 - 1 - 128].any() and not plain[240, 128].any()
    numbered = drawing.draw_hands(FRAME.copy(), [hand(0.2, 0.5)], mirror=True, show_numbers=True)
    assert not np.array_equal(plain, numbered)


def test_points_outside_the_image_do_not_crash():
    drawing.draw_hands(FRAME.copy(), [hand(1.4, -0.3)], mirror=True, show_numbers=True)


# ----------------------------------------------------- real model (no camera)
def real_landmarker(mode):
    spec, options = load_config()
    if not spec.path.is_file():
        pytest.skip("model not downloaded")
    return hl.HandLandmarker(spec, dataclasses.replace(options, running_mode=mode))


@pytest.mark.real_model
def test_video_mode_with_the_real_model():
    with real_landmarker("VIDEO") as landmarker:
        assert landmarker.detect_for_video(FRAME, 0) == []
        assert landmarker.detect_for_video(FRAME, 33) == []
        for bad in (33, 10, 40.5):
            with pytest.raises(hl.HandLandmarkerError, match="strictly increasing"):
                landmarker.detect_for_video(FRAME, bad)
        with pytest.raises(hl.HandLandmarkerError, match="VIDEO mode"):
            landmarker.detect(FRAME)
        with pytest.raises(hl.InvalidImageError):
            landmarker.detect_for_video(None, 50)
    with pytest.raises(hl.HandLandmarkerError, match="closed"):
        landmarker.detect_for_video(FRAME, 60)


@pytest.mark.real_model
def test_image_mode_still_works():
    with real_landmarker("IMAGE") as landmarker:
        assert landmarker.detect(FRAME) == []
        with pytest.raises(hl.HandLandmarkerError, match="IMAGE mode"):
            landmarker.detect_for_video(FRAME, 0)
