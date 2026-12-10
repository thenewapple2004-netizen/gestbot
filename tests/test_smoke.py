"""Smoke tests for the project foundation."""

import importlib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    "module",
    [
        "gesturecontrol",
        "gesturecontrol.vision",
        "gesturecontrol.features",
        "gesturecontrol.dataset",
        "gesturecontrol.models",
        "gesturecontrol.evaluation",
        "gesturecontrol.utils",
    ],
)
def test_project_package_imports(module):
    importlib.import_module(module)


@pytest.mark.parametrize(
    "module",
    ["cv2", "mediapipe", "numpy", "pandas", "sklearn", "matplotlib", "joblib"],
)
def test_dependency_imports(module):
    importlib.import_module(module)


@pytest.mark.parametrize(
    "directory",
    ["data/raw", "data/processed", "artifacts/models", "artifacts/results", "configs", "docs"],
)
def test_project_directory_exists(directory):
    assert (ROOT / directory).is_dir()
