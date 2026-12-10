"""Webcam tests with a fake capture device. No physical camera is used."""

import cv2
import numpy as np
import pytest

from gesturecontrol.utils.fps import FpsMeter
from gesturecontrol.vision import preview
from gesturecontrol.vision.camera import (
    Camera,
    CameraError,
    CameraSettings,
    is_valid_frame,
    load_camera_settings,
)


def gradient(width=640, height=480):
    frame = np.zeros((height, width, 3), np.uint8)
    frame[:, : width // 2] = 200  # left half bright, so mirroring is visible
    return frame


class FakeCapture:
    def __init__(self, opened=True, frames=None, accept=True):
        self.opened, self.accept = opened, accept
        self.frames = list(frames) if frames is not None else None
        self.released = 0
        self.settings = {}

    def isOpened(self):
        return self.opened

    def set(self, prop, value):
        self.settings[prop] = value
        return self.accept

    def get(self, prop):
        return float(self.settings.get(prop, 0))

    def getBackendName(self):
        return "FAKE"

    def read(self):
        if self.frames is None:
            return True, gradient()
        frame = self.frames.pop(0) if self.frames else None
        return frame is not None, frame

    def release(self):
        self.released += 1


def make_camera(capture, **settings):
    return Camera(CameraSettings(**settings), capture_factory=lambda *a: capture, retry_delay=0)


def test_default_configuration():
    settings = load_camera_settings()
    assert (settings.camera_index, settings.width, settings.height, settings.fps) == (0, 640, 480, 30)
    assert settings.window_title == "Gestro"
    assert load_camera_settings(backend="dshow", width=None).backend == "dshow"


@pytest.mark.parametrize(
    "change",
    [{"camera_index": -1}, {"width": 0}, {"fps": 2.5}, {"backend": "v4l"},
     {"mirror_preview": "yes"}, {"window_title": " "}, {"max_consecutive_failures": 0}],
)
def test_invalid_configuration(change):
    with pytest.raises(ValueError):
        CameraSettings(**change)


def test_successful_initialization_and_cleanup():
    capture = FakeCapture()
    opens = []
    camera = Camera(CameraSettings(), capture_factory=lambda *a: opens.append(a) or capture)
    with camera:
        camera.open()  # a second call must not reopen
        assert camera.frame_size == (640, 480)
        assert camera.reported_properties()["fps"] == 30
        assert camera.warnings == []
    assert opens == [(0, cv2.CAP_MSMF)]
    assert capture.released == 1 and not camera.is_open
    camera.release()
    assert capture.released == 1


def test_unavailable_camera_is_released():
    capture = FakeCapture(opened=False)
    with pytest.raises(CameraError, match="Could not open camera 3"):
        make_camera(capture, camera_index=3).open()
    assert capture.released == 1


def test_camera_that_opens_but_never_delivers():
    capture = FakeCapture(frames=[])
    with pytest.raises(CameraError, match="No valid frame after 4"):
        make_camera(capture, max_consecutive_failures=4).open()
    assert capture.released == 1


def test_unsupported_settings_are_reported():
    camera = make_camera(FakeCapture(frames=[gradient(320, 240)], accept=False))
    with camera:
        text = " ".join(camera.warnings)
        assert "did not accept" in text and "receiving 320x240" in text


def test_single_failure_recovers_and_repeated_failures_raise():
    capture = FakeCapture(frames=[gradient(), None, gradient()])
    with pytest.raises(CameraError):
        with make_camera(capture, max_consecutive_failures=3) as camera:
            assert camera.read() is None
            assert camera.read() is not None
            assert camera.failed_reads == 1
            for _ in range(3):
                camera.read()
    assert capture.released == 1  # released even though an error was raised


def test_read_without_open():
    with pytest.raises(CameraError, match="not open"):
        make_camera(FakeCapture()).read()


@pytest.mark.parametrize(
    "frame",
    [None, np.zeros((4, 4), np.uint8), np.zeros((4, 4, 4), np.uint8),
     np.zeros((4, 4, 3), np.float32), np.zeros((0, 4, 3), np.uint8)],
)
def test_invalid_frames(frame):
    assert not is_valid_frame(frame)


def test_fps_calculation():
    times = iter([0.0, 0.1, 0.2, 0.3, 0.8])
    meter = FpsMeter(window=3, clock=lambda: next(times))
    assert meter.tick() == 0.0
    assert meter.tick() == pytest.approx(10)
    meter.tick()
    meter.tick()
    assert meter.tick() == pytest.approx(2 / 0.6)  # only the last 3 stamps count


@pytest.mark.parametrize("mirror", [True, False])
def test_mirroring_does_not_change_the_captured_frame(mirror):
    frame = gradient()
    original = frame.copy()
    display = preview.make_display_frame(frame, mirror)
    preview.draw_overlay(display, ["Gestro"])
    assert np.array_equal(frame, original)
    assert bool(display[400, -1, 0] == 200) is mirror


class FakeGui:
    def __init__(self, keys=(), visible=1.0, fail=False):
        self.keys, self.visible, self.fail = list(keys), visible, fail
        self.shown, self.destroyed = 0, False

    def namedWindow(self, *args):
        pass

    def imshow(self, *args):
        if self.fail:
            raise cv2.error("no display")
        self.shown += 1

    def waitKey(self, delay):
        return self.keys.pop(0) if self.keys else -1

    def getWindowProperty(self, *args):
        return self.visible

    def destroyAllWindows(self):
        self.destroyed = True


@pytest.mark.parametrize(
    "gui, reason",
    [(FakeGui(keys=[-1, ord("q")]), "key"), (FakeGui(keys=[27]), "key"),
     (FakeGui(visible=0.0), "window closed")],
)
def test_preview_exits(gui, reason):
    with make_camera(FakeCapture()) as camera:
        assert preview.run_preview(camera, max_seconds=5, gui=gui)["exit_reason"] == reason
    assert gui.destroyed and gui.shown >= 1


def test_preview_gui_error_closes_windows():
    gui = FakeGui(fail=True)
    with make_camera(FakeCapture()) as camera:
        with pytest.raises(preview.PreviewError):
            preview.run_preview(camera, max_seconds=5, gui=gui)
    assert gui.destroyed
