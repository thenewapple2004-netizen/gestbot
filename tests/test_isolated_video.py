import io
import json
import os
import subprocess
import sys

import numpy as np
import pytest

from gesturecontrol.vision import isolated_client, isolated_worker, isolation
from gesturecontrol.vision.config import REPOSITORY
from gesturecontrol.vision.drawing import HAND_CONNECTIONS
from gesturecontrol.vision.hand_landmarker import DetectedHand, HandLandmarkerError


class Detector:
    def __init__(self):
        self.seen = []

    def detect_for_video(self, image, timestamp_ms):
        if self.seen and timestamp_ms <= self.seen[-1][1]:
            raise HandLandmarkerError("Timestamps must be strictly increasing")
        self.seen.append((image.copy(), timestamp_ms))
        return [DetectedHand("Left", 0.9, np.full((21, 3), 0.25, np.float32), None)]


def frame_request(image, timestamp):
    header = {"width": image.shape[1], "height": image.shape[0], "timestamp_ms": timestamp}
    return json.dumps(header).encode() + b"\n" + image.tobytes()


def test_worker_serves_frames_in_order_and_stops_at_end_of_pipe():
    image = np.arange(4 * 6 * 3, dtype=np.uint8).reshape(4, 6, 3)
    source = io.BytesIO(frame_request(image, 5) + frame_request(image, 5)
                        + frame_request(image, 9) + frame_request(image, 10)[:-1])
    detector, replies = Detector(), []
    isolated_worker.serve_frames(detector, source, replies.append)
    assert [t for _, t in detector.seen] == [5, 9]
    assert np.array_equal(detector.seen[0][0], image)
    assert len(replies) == 3 and "strictly increasing" in replies[1]["error"]
    assert replies[0]["hands"][0]["handedness"] == "Left"


@pytest.fixture
def fake_launch(monkeypatch):
    """A worker whose replies are written in advance; no process is started."""
    held = []

    def install(replies):
        def launch(arguments, stdin, stdout, stderr):
            held.append(os.dup(stdin))  # a real child keeps its end of the pipe open
            os.write(stdout, "".join(json.dumps(r) + "\n" for r in replies).encode())
            return 0, 0

        monkeypatch.setattr(isolation, "launch", launch)
        monkeypatch.setattr(isolation, "wait", lambda *args: 0)
        monkeypatch.setattr(isolation, "terminate", lambda pid: None)

    yield install
    for descriptor in held:
        os.close(descriptor)


READY = {"ready": True, "network_blocked": True, "running_mode": "VIDEO"}
HAND = {"handedness": "Right", "score": 0.8, "landmarks": [[0.5, 0.5, 0.0]] * 21, "world": None}


@pytest.mark.skipif(sys.platform != "win32", reason="Windows pipes")
def test_client_returns_hands_and_reports_errors(fake_launch):
    fake_launch([READY, {"ms": 1.5, "hands": [HAND]}, {"error": "bad frame"}])
    image = np.zeros((4, 6, 3), np.uint8)
    with isolated_client.IsolatedVideoLandmarker() as landmarker:
        hands = landmarker.detect_for_video(image, 1)
        assert hands[0].handedness == "Right" and hands[0].landmarks.shape == (21, 3)
        assert landmarker.worker_ms == [1.5]
        with pytest.raises(HandLandmarkerError, match="bad frame"):
            landmarker.detect_for_video(image, 2)
        with pytest.raises(HandLandmarkerError, match="uint8"):
            landmarker.detect_for_video(image.astype(float), 3)


@pytest.mark.skipif(sys.platform != "win32", reason="Windows pipes")
@pytest.mark.parametrize("ready", [{**READY, "network_blocked": False},
                                   {**READY, "running_mode": "IMAGE"},
                                   {"error": "network is not blocked"}])
def test_client_refuses_a_worker_without_proof_of_isolation(fake_launch, ready):
    fake_launch([ready])
    with pytest.raises(isolation.IsolationError):
        isolated_client.IsolatedVideoLandmarker()


def test_skeleton_list_matches_mediapipe():
    vision = pytest.importorskip("mediapipe.tasks.python.vision")
    official = [(c.start, c.end) for c in vision.HandLandmarksConnections.HAND_CONNECTIONS]
    assert sorted(HAND_CONNECTIONS) == sorted(official)


def test_camera_process_never_loads_mediapipe():
    code = ("import runpy, sys; runpy.run_path(sys.argv[1], run_name='imported');"
            "print('mediapipe' in sys.modules)")
    script = str(REPOSITORY / "scripts/hand_preview.py")
    result = subprocess.run([sys.executable, "-B", "-c", code, script],
                            capture_output=True, text=True, check=True)
    assert result.stdout.strip() == "False"
