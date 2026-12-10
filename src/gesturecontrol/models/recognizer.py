"""Detected hands -> gesture, using the selected model and the training transformations.

Nothing about the preprocessing is written again here: coordinates come from
features.normalization and the 96 inputs from models.experiments. Scores are the
share of tree votes, not the probability that the answer is right.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from gesturecontrol.evaluation.classification import NO_GESTURE
from gesturecontrol.features import normalization as nz
from gesturecontrol.models import experiments as ex
from gesturecontrol.models import random_forest as rf
from gesturecontrol.vision.config import REPOSITORY

CONFIG = REPOSITORY / "configs" / "live_recognition.json"
SIDES = ("Left", "Right")


@dataclass(frozen=True)
class Recognition:
    """Result for one hand in one frame. status: gesture, no_gesture, uncertain or invalid."""

    status: str
    label: str | None  # the model's best class, also when uncertain
    score: float
    handedness: str
    handedness_score: float
    probabilities: np.ndarray | None = None

    def text(self) -> str:
        if self.status == "invalid":
            return "Invalid landmarks"
        if self.status == "uncertain":
            return f"Uncertain ({self.label} {self.score:.2f})"
        return f"{self.label} {self.score:.2f}"


def load_settings(path: Path = CONFIG) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


class Recognizer:
    """Loads the selected model once and refuses anything that differs from the config."""

    def __init__(self, settings: dict, current: dict, folder: Path | None = None,
                 clock=time.perf_counter):
        folder = Path(folder) if folder else REPOSITORY / settings["model_folder"]
        stem = settings["model"]
        sidecar = folder / f"{stem}.json"
        if not sidecar.is_file():
            raise rf.ModelError(f"Selected model {stem} is missing from {folder}")
        metadata = json.loads(sidecar.read_text(encoding="utf-8"))
        expected = {
            "model_sha256": settings["model_sha256"],
            "transform_fingerprint": settings["transform_fingerprint"],
            "transform": settings["transform"], "input_features": settings["input_features"],
            "classes": settings["classes"],
        }
        wrong = [key for key, value in expected.items() if metadata.get(key) != value]
        if metadata.get("config", {}).get("params", {}).get("n_estimators") != settings["trees"]:
            wrong.append("trees")
        if wrong:
            raise rf.ModelError(f"{stem} does not match the selected model: {', '.join(wrong)}")
        if not 0 <= settings["threshold"] <= 1:
            raise rf.ModelError("threshold must be between 0 and 1")
        candidate = ex.load_candidate(folder, stem, current, n_jobs=1)
        self.model, self.transform = candidate.model, candidate.transform
        self.classes = [str(c) for c in candidate.classes_]
        if self.classes != settings["classes"]:
            raise rf.ModelError("Model classes differ from the configuration")
        self.threshold, self.stem, self._clock = float(settings["threshold"]), stem, clock
        self.last_timing: dict | None = None
        self._trees = [estimator.tree_ for estimator in self.model.estimators_]

    def predict_proba(self, inputs: np.ndarray) -> np.ndarray:
        """The same numbers as model.predict_proba with n_jobs=1, with less overhead.

        scikit-learn sends every tree through its parallel-job machinery. Here the
        trees are called directly and summed in the same order, then divided by
        their number, as ForestClassifier.predict_proba does.
        """
        X = np.ascontiguousarray(inputs, dtype=np.float32)
        if X.ndim != 2 or X.shape[1] != self.model.n_features_in_ or not np.isfinite(X).all():
            raise rf.ModelError("Classifier inputs have the wrong shape or are not finite")
        total = np.zeros((len(X), len(self.classes)), dtype=np.float64)
        for tree in self._trees:
            total += tree.predict(X)[:, : len(self.classes)]
        total /= len(self._trees)
        return total

    def _decide(self, hand, probabilities: np.ndarray) -> Recognition:
        best = int(probabilities.argmax())
        label, score = self.classes[best], float(probabilities[best])
        if score < self.threshold - 1e-12:  # 80 of 100 votes counts as 0.80
            status = "uncertain"
        else:
            status = "no_gesture" if label == NO_GESTURE else "gesture"
        return Recognition(status, label, score, hand.handedness, hand.handedness_score,
                           probabilities)

    def recognize(self, hands: list, width: int, height: int) -> list[Recognition]:
        """One result per detected hand, in the same order; one model call per frame."""
        self.last_timing = None
        results: list[Recognition | None] = [
            Recognition("invalid", None, 0.0, h.handedness, h.handedness_score) for h in hands]
        start = self._clock()
        rows, usable = [], []
        for index, hand in enumerate(hands):
            if hand.handedness not in SIDES:
                continue
            try:
                rows.append(nz.hand_features(hand, width, height).values)
                usable.append(index)
            except nz.InvalidLandmarksError:
                continue
        if not rows:
            return results
        normalized = self._clock()
        inputs = ex.apply(np.stack(rows), np.array([hands[i].handedness for i in usable]),
                          self.transform)
        transformed = self._clock()
        probabilities = self.predict_proba(inputs)
        done = self._clock()
        self.last_timing = {"normalization_ms": (normalized - start) * 1000,
                            "geometry_ms": (transformed - normalized) * 1000,
                            "forest_ms": (done - transformed) * 1000}
        for index, row in zip(usable, probabilities):
            results[index] = self._decide(hands[index], row)
        return results
