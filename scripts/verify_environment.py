"""Verify the Phase 1 development environment.

Exits with code 0 when every required check passes and 1 otherwise.
It does not open the webcam, open a window or download model files.
"""

from __future__ import annotations

import importlib
import re
import sys
from importlib import metadata
from pathlib import Path

REQUIREMENTS = Path(__file__).resolve().parents[1] / "requirements.txt"

# Distribution name -> import name
MODULES = {
    "mediapipe": "mediapipe",
    "opencv-contrib-python": "cv2",
    "numpy": "numpy",
    "pandas": "pandas",
    "scikit-learn": "sklearn",
    "matplotlib": "matplotlib",
    "joblib": "joblib",
    "pytest": "pytest",
}

CONFLICTING_OPENCV = (
    "opencv-python",
    "opencv-python-headless",
    "opencv-contrib-python-headless",
)

failures: list[str] = []


def report(ok: bool, message: str) -> None:
    print(f"[{'PASS' if ok else 'FAIL'}] {message}")
    if not ok:
        failures.append(message)


def pinned_versions() -> dict[str, str]:
    text = REQUIREMENTS.read_text(encoding="utf-8")
    return dict(re.findall(r"^([A-Za-z0-9_.-]+)==([^\s#]+)", text, re.MULTILINE))


def check_interpreter() -> None:
    report(
        sys.version_info[:2] == (3, 11),
        f"Python 3.11 required, running {sys.version.split()[0]}",
    )
    report(
        sys.prefix != sys.base_prefix,
        f"Running inside a virtual environment (interpreter: {sys.executable})",
    )


def check_libraries() -> None:
    pins = pinned_versions()
    for distribution, module in MODULES.items():
        try:
            importlib.import_module(module)
            installed = metadata.version(distribution)
        except Exception as error:  # DLL load errors are not always ImportError
            report(False, f"{distribution}: {type(error).__name__}: {error}")
            continue
        expected = pins.get(distribution)
        report(
            installed == expected,
            f"{distribution} {installed} (requirements.txt: {expected})",
        )


def check_project_package() -> None:
    try:
        importlib.import_module("gesturecontrol")
        report(True, "gesturecontrol package is importable")
    except ImportError as error:
        report(False, f"gesturecontrol not importable ({error}). Run: pip install -e . --no-deps")


def check_opencv() -> None:
    for distribution in CONFLICTING_OPENCV:
        try:
            version = metadata.version(distribution)
        except metadata.PackageNotFoundError:
            continue
        report(False, f"Conflicting OpenCV distribution installed: {distribution} {version}")

    try:
        import cv2

        print(f"       cv2.__version__ = {cv2.__version__}")
        needed = ("VideoCapture", "cvtColor", "imshow", "waitKey", "destroyAllWindows")
        missing = [name for name in needed if not hasattr(cv2, name)]
        report(not missing, f"OpenCV APIs present (missing: {missing or 'none'})")
        # The functions exist even in headless builds, so check the GUI backend too.
        has_gui = re.search(
            r"(GUI:[ \t]+\S*(WIN32|GTK|QT|COCOA)|(Win32 UI|GTK\+?|QT\d?|Cocoa):[ \t]+YES)",
            cv2.getBuildInformation(),
            re.IGNORECASE,
        )
        report(bool(has_gui), "OpenCV was built with a GUI backend")
    except Exception as error:
        report(False, f"OpenCV check failed: {type(error).__name__}: {error}")


def check_mediapipe_tasks() -> None:
    try:
        import mediapipe as mp
        import numpy as np
        from mediapipe.tasks import python as mp_tasks
        from mediapipe.tasks.python import vision

        mp_tasks.BaseOptions
        vision.HandLandmarkerOptions
        vision.RunningMode
        vision.HandLandmarker.create_from_options
        vision.HandLandmarker.detect
        vision.HandLandmarker.detect_for_video
        report(True, "MediaPipe Tasks Hand Landmarker API is available")

        # Building an Image exercises the native library without needing a model.
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.zeros((8, 8, 3), dtype=np.uint8))
        report((image.width, image.height) == (8, 8), "MediaPipe native library works")
    except Exception as error:
        report(False, f"MediaPipe check failed: {type(error).__name__}: {error}")


def main() -> int:
    check_interpreter()
    check_libraries()
    check_project_package()
    check_opencv()
    check_mediapipe_tasks()

    if failures:
        print(f"\nEnvironment verification FAILED ({len(failures)} check(s)).")
        return 1
    print("\nEnvironment verification PASSED.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
