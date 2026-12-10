import json
import tomllib

import numpy as np
import pytest

from gesturecontrol.features import normalization as nz
from gesturecontrol.features.synthetic import as_landmarks, hand
from gesturecontrol.vision import hand_landmarker as hl
from gesturecontrol.vision import isolation
from gesturecontrol.vision.config import REPOSITORY, load_config
from gesturecontrol.vision.pipeline import HandPipeline


@pytest.mark.skipif(isolation.is_isolated(), reason="checks the refusal outside the sandbox")
@pytest.mark.parametrize("mode", ["IMAGE", "VIDEO"])
def test_mediapipe_refuses_to_start_outside_the_sandbox(mode, monkeypatch):
    spec, options = load_config()
    if not spec.path.is_file():
        pytest.skip("model not downloaded")
    from mediapipe.tasks.python import vision

    def never(*args):
        raise AssertionError("the MediaPipe task must not be created")

    monkeypatch.setattr(vision.HandLandmarker, "create_from_options", never)
    with pytest.raises(hl.IsolationRequiredError, match="no-network sandbox"):
        hl.HandLandmarker(spec, options)


def test_no_script_creates_an_unrestricted_landmarker():
    for path in (REPOSITORY / "scripts").glob("*.py"):
        assert "HandLandmarker(" not in path.read_text(encoding="utf-8"), path.name


def test_capture_setting_that_prevents_the_native_crash():
    config = tomllib.loads((REPOSITORY / "pyproject.toml").read_text(encoding="utf-8"))
    assert "--capture=sys" in config["tool"]["pytest"]["ini_options"]["addopts"]


@pytest.mark.parametrize("count", [0, 1, 2])
def test_zero_one_two_hands_flow_to_features(count):
    hands = [hl.DetectedHand(side, 0.9, as_landmarks(hand(), 640, 480), None)
             for side in ("Left", "Right")[:count]]

    class Fake:
        def detect_for_video(self, image, timestamp_ms):
            return hands

    pipeline = HandPipeline(Fake())
    pipeline(np.zeros((480, 640, 3), np.uint8), 30.0)
    features = [nz.hand_features(h, 640, 480) for h in pipeline.hands]
    assert [f.handedness for f in features] == ["Left", "Right"][:count]
    for item in features:
        nz.validate_features(item.values)


def test_schema_fingerprints_detect_any_change():
    spec, options = load_config()
    current = nz.feature_metadata(spec, options)
    nz.check_compatible(json.loads(json.dumps(current)), current)
    assert current["schema"]["names"][:4] == ["x0", "y0", "z0", "x1"]
    assert current["schema"]["names"][-1] == "z20" and current["schema"]["length"] == 63
    for key in ("schema_fingerprint", "extraction_fingerprint"):
        with pytest.raises(nz.SchemaMismatchError):
            nz.check_compatible({**current, key: "0" * 16}, current)
    other = type(options)(num_hands=1)
    assert nz.feature_metadata(spec, other)["extraction_fingerprint"] != current["extraction_fingerprint"]


@pytest.mark.parametrize("bad", [np.zeros(62, np.float32), np.zeros((2, 63)),
                                 np.full(63, np.nan, np.float32), [0.0] * 63])
def test_invalid_feature_tables_are_rejected(bad):
    with pytest.raises(nz.SchemaMismatchError):
        nz.validate_features(bad)
