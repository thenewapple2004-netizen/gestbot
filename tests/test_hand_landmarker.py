"""Tests for model download, configuration and static-image detection."""

import dataclasses
import hashlib
import io
import urllib.error
import urllib.request
from types import SimpleNamespace

import numpy as np
import pytest

from gesturecontrol.vision import hand_landmarker as hl
from gesturecontrol.vision import model_assets
from gesturecontrol.vision.config import LandmarkerOptions, ModelSpec, load_config

CONTENT = b"fake model bytes" * 100


@pytest.fixture
def spec(tmp_path):
    return ModelSpec(
        name="fake", version="1", url="https://example.invalid/m.task",
        path=tmp_path / "assets" / "m.task", size_bytes=len(CONTENT),
        sha256=hashlib.sha256(CONTENT).hexdigest(), md5=hashlib.md5(CONTENT).hexdigest(),
        license="none",
    )


def serve(monkeypatch, payload=None, error=None):
    calls = []

    def fake_urlopen(url, timeout):
        calls.append(url)
        if error:
            raise error
        return io.BytesIO(payload)

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    return calls


def test_default_configuration():
    spec, options = load_config()
    assert spec.url.startswith("https://storage.googleapis.com/") and "/1/" in spec.url
    assert spec.path.name == "hand_landmarker.task" and spec.path.parent.name == "mediapipe"
    assert options == LandmarkerOptions()
    assert options.num_hands == 2


@pytest.mark.parametrize(
    "change", [{"num_hands": 0}, {"min_tracking_confidence": 1.5}, {"delegate": "GPU"},
               {"running_mode": "LIVE_STREAM"}]
)
def test_invalid_options_are_rejected(change):
    with pytest.raises(ValueError):
        LandmarkerOptions(**change)


def test_download_once_then_reuse(spec, monkeypatch):
    calls = serve(monkeypatch, CONTENT)
    assert model_assets.download_model(spec) is True
    assert model_assets.download_model(spec) is False
    assert len(calls) == 1
    assert spec.path.read_bytes() == CONTENT
    assert spec.path.with_suffix(".download.json").is_file()


@pytest.mark.parametrize("payload", [CONTENT[:50], CONTENT + b"x", b"X" * len(CONTENT)])
def test_bad_download_leaves_no_file(spec, monkeypatch, payload):
    serve(monkeypatch, payload)
    with pytest.raises(model_assets.ModelAssetError):
        model_assets.download_model(spec)
    assert list(spec.path.parent.iterdir()) == []


def test_network_failure_is_reported(spec, monkeypatch):
    serve(monkeypatch, error=urllib.error.URLError("offline"))
    with pytest.raises(model_assets.ModelAssetError, match="download failed"):
        model_assets.download_model(spec)
    assert not spec.path.exists()


def test_missing_and_invalid_model_files(spec):
    with pytest.raises(model_assets.ModelAssetError, match="not found"):
        hl.HandLandmarker(spec)
    spec.path.parent.mkdir(parents=True)
    spec.path.write_bytes(b"corrupt")
    with pytest.raises(model_assets.ModelAssetError, match="Invalid model file"):
        hl.HandLandmarker(spec)


@pytest.mark.real_model
def test_unloadable_model_gives_clear_error(spec):
    # Passes the checksum test but is not a MediaPipe bundle.
    spec.path.parent.mkdir(parents=True)
    spec.path.write_bytes(CONTENT)
    with pytest.raises(hl.HandLandmarkerError, match="Could not initialize"):
        hl.HandLandmarker(spec)


def test_unsupported_mediapipe(monkeypatch, spec):
    monkeypatch.setitem(__import__("sys").modules, "mediapipe", None)
    with pytest.raises(hl.UnsupportedMediaPipeError):
        hl.HandLandmarker(spec)


def test_bgr_is_converted_to_rgb():
    blue = np.zeros((2, 3, 3), np.uint8)
    blue[:, :, 0] = 255
    assert hl.to_rgb(blue)[0, 0].tolist() == [0, 0, 255]


@pytest.mark.parametrize(
    "image",
    [None, np.zeros((10, 10), np.uint8), np.zeros((10, 10, 4), np.uint8),
     np.zeros((10, 10, 3), np.float32), np.zeros((0, 10, 3), np.uint8)],
)
def test_invalid_images_are_rejected(image):
    with pytest.raises(hl.InvalidImageError):
        hl.to_rgb(image)


def fake_result(count=21, value=0.5):
    points = [SimpleNamespace(x=value, y=0.5, z=0.0) for _ in range(count)]
    category = SimpleNamespace(category_name="Left", score=0.9)
    return SimpleNamespace(
        hand_landmarks=[points], hand_world_landmarks=[points], handedness=[[category]]
    )


def test_result_parsing():
    hand = hl.parse_result(fake_result())[0]
    assert hand.handedness == "Left"
    assert hand.landmarks.shape == hand.world_landmarks.shape == (21, 3)


@pytest.mark.parametrize("result", [fake_result(count=20), fake_result(value=float("nan"))])
def test_malformed_landmarks_are_rejected(result):
    with pytest.raises(hl.HandLandmarkerError):
        hl.parse_result(result)


@pytest.mark.real_model
def test_real_model_on_empty_image_and_close():
    spec, options = load_config()
    if not spec.path.is_file():
        pytest.skip("model not downloaded: run scripts/download_hand_model.py")
    with hl.HandLandmarker(spec, options) as landmarker:
        assert landmarker.detect(np.zeros((240, 320, 3), np.uint8)) == []
    with pytest.raises(hl.HandLandmarkerError, match="closed"):
        landmarker.detect(np.zeros((240, 320, 3), np.uint8))
    landmarker.close()  # closing twice is harmless
    assert dataclasses.is_dataclass(options)
