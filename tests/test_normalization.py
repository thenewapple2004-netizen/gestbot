import numpy as np
import pytest

from gesturecontrol.features import normalization as nz
from gesturecontrol.features.synthetic import as_landmarks, hand, inverted
from gesturecontrol.vision.hand_landmarker import DetectedHand


def features(points, width=640, height=480, wrist=(0.5, 0.7)):
    return nz.feature_vector(as_landmarks(points, width, height, wrist), width, height)


def test_shape_dtype_order_and_names():
    landmarks = as_landmarks(hand(), 640, 480)
    shape, _ = nz.normalize(landmarks, 640, 480)
    values = nz.feature_vector(landmarks, 640, 480)
    assert values.shape == (63,) and values.dtype == np.float32
    assert values[3 * 8 + 1] == shape[8, 1]
    assert len(nz.FEATURE_NAMES) == 63 and nz.FEATURE_NAMES[:4] == ("x0", "y0", "z0", "x1")
    assert len(nz.LANDMARK_NAMES) == 21


def test_landmark_order_matches_mediapipe():
    vision = pytest.importorskip("mediapipe.tasks.python.vision.hand_landmarker")
    order = [item.name for item in vision.HandLandmark]
    assert order[0] == "WRIST" and [order[i] for i in nz.KNUCKLES] == [
        "INDEX_FINGER_MCP", "MIDDLE_FINGER_MCP", "RING_FINGER_MCP", "PINKY_MCP"]


def test_wrist_becomes_origin_and_palm_size_becomes_one():
    shape, size = nz.normalize(as_landmarks(hand(), 640, 480), 640, 480)
    assert np.allclose(shape[0], 0)
    assert nz.palm_size(shape) == pytest.approx(1.0, abs=1e-6) and size > 80


def test_translation_scale_and_depth_origin_do_not_matter():
    base = features(hand())
    assert np.allclose(features(hand(), wrist=(0.2, 0.4)), base, atol=1e-5)
    assert np.allclose(features(hand() * 0.25), base, atol=1e-5)
    assert np.allclose(features(hand() * 2.5), base, atol=1e-5)
    assert np.allclose(features(hand() + (0, 0, 40)), base, atol=1e-5)


@pytest.mark.parametrize("width,height", [(640, 480), (480, 640), (1920, 1080), (384, 512)])
def test_same_pixel_shape_gives_same_features_for_any_image_size(width, height):
    pose = hand("peace")
    assert np.allclose(features(pose, width, height), features(pose), atol=1e-5)


def test_without_aspect_correction_the_shape_would_be_distorted():
    wide = as_landmarks(hand(), 1920, 1080)
    tall = as_landmarks(hand(), 1080, 1920)
    assert not np.allclose(wide - wide[0], tall - tall[0], atol=1e-3)


@pytest.mark.parametrize("pose", ["open", "peace"])
def test_orientation_is_preserved(pose):
    upright, upside_down = features(hand(pose)), features(inverted(hand(pose)))
    assert np.allclose(upside_down[1::3], -upright[1::3], atol=1e-5)
    assert np.abs(upright - upside_down).max() > 1


def test_mirrored_hands_stay_different():
    assert not np.allclose(features(hand()), features(hand() * (-1, 1, 1)))


def test_palm_scale_ignores_finger_bending_unlike_maximum_distance():
    def longest(points):
        return np.linalg.norm(points - points[0], axis=1).max()

    assert nz.palm_size(hand("fist")) == nz.palm_size(hand("open"))
    assert longest(hand("open")) > 1.5 * longest(hand("fist"))


@pytest.mark.parametrize("bad", [np.zeros((20, 3)), np.zeros((21, 2)), np.zeros(63),
                                 [["a"] * 3] * 21])
def test_wrong_shape_or_type_is_rejected(bad):
    with pytest.raises(nz.InvalidLandmarksError):
        nz.feature_vector(bad, 640, 480)


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_non_finite_values_are_rejected(value):
    landmarks = as_landmarks(hand(), 640, 480)
    landmarks[7, 2] = value
    with pytest.raises(nz.InvalidLandmarksError, match="NaN or infinite"):
        nz.feature_vector(landmarks, 640, 480)


@pytest.mark.parametrize("size", [(0, 480), (640, -1), (640.5, 480), (True, 480)])
def test_invalid_image_size_is_rejected(size):
    with pytest.raises(nz.InvalidLandmarksError):
        nz.feature_vector(as_landmarks(hand(), 640, 480), *size)


def test_degenerate_hand_is_rejected():
    with pytest.raises(nz.InvalidLandmarksError, match="Degenerate"):
        nz.feature_vector(np.full((21, 3), 0.5), 640, 480)


def test_deterministic_input_untouched_and_metadata_kept_apart():
    landmarks = as_landmarks(hand(), 640, 480)
    before = landmarks.copy()
    detected = DetectedHand("Left", 0.8, landmarks, None)
    first, second = (nz.hand_features(detected, 640, 480) for _ in range(2))
    assert np.array_equal(first.values, second.values) and np.array_equal(landmarks, before)
    assert first.handedness == "Left" and first.schema_version == nz.SCHEMA_VERSION
    assert first.values.shape == (63,)
