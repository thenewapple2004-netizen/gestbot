"""Input transformations for candidate models and the pre-declared decision rules."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from gesturecontrol.features import geometry_features as gf
from gesturecontrol.features import normalization as nz
from gesturecontrol.models import random_forest as rf

KEYS = ("mirror_left", "geometry", "handedness_flag")


def full_transform(transform: dict | None) -> dict:
    transform = transform or {}
    if set(transform) - set(KEYS):
        raise rf.ModelError(f"Unknown transformation: {sorted(set(transform) - set(KEYS))}")
    return {key: bool(transform.get(key, False)) for key in KEYS}


def feature_names(transform: dict) -> list[str]:
    names = list(nz.FEATURE_NAMES)
    if transform["geometry"]:
        names += gf.NAMES
    if transform["handedness_flag"]:
        names.append("handedness_is_right")
    return names


def transform_metadata(transform: dict) -> dict:
    """Stored with every candidate and compared again when it is loaded."""
    definition = {
        "transform": transform, "names": feature_names(transform),
        "mirror_left": "x := -x for every landmark when predicted handedness is Left",
        "handedness_is_right": "1 if MediaPipe predicts Right, 0 if Left",
        "geometry": gf.schema() if transform["geometry"] else None,
    }
    text = json.dumps(definition, sort_keys=True)
    return {"transform": transform, "input_features": len(definition["names"]),
            "input_names": definition["names"],
            "transform_fingerprint": hashlib.sha256(text.encode()).hexdigest()[:16]}


def apply(X: np.ndarray, handedness: np.ndarray | None, transform: dict) -> np.ndarray:
    """From the 63 coordinates (and predicted handedness) to a model's input."""
    nz.validate_features(X)
    X = np.atleast_2d(X)
    if transform["mirror_left"] or transform["handedness_flag"]:
        if handedness is None:
            raise rf.ModelError("This model needs the predicted handedness")
        handedness = np.atleast_1d(np.asarray(handedness, dtype=str))
        if len(handedness) != len(X) or not set(handedness) <= {"Left", "Right"}:
            raise rf.ModelError("Handedness must be 'Left' or 'Right', one per hand")
    if transform["mirror_left"]:
        X = X.copy()
        X[np.ix_(handedness == "Left", np.arange(0, 63, 3))] *= -1
    parts = [X]
    if transform["geometry"]:
        parts.append(gf.geometry_features(X))
    if transform["handedness_flag"]:
        parts.append((handedness == "Right").astype(np.float32)[:, None])
    return np.hstack(parts) if len(parts) > 1 else X


class Candidate:
    """A model together with the transformation of its inputs."""

    def __init__(self, model, transform: dict):
        self.model, self.transform = model, transform
        self.classes_ = model.classes_

    def predict_proba(self, X: np.ndarray, handedness=None) -> np.ndarray:
        return self.model.predict_proba(apply(X, handedness, self.transform))


def load_candidate(folder: Path, stem: str, current: dict, n_jobs: int = 1) -> Candidate:
    """Checks the stored transformation against the code before loading the model."""
    sidecar = folder / f"{stem}.json"
    if not sidecar.is_file():
        raise rf.ModelError(f"Model or metadata missing for {stem}")
    metadata = json.loads(sidecar.read_text(encoding="utf-8"))
    transform = full_transform(metadata.get("transform"))
    expected = transform_metadata(transform)
    if metadata.get("transform_fingerprint") != expected["transform_fingerprint"]:
        raise nz.SchemaMismatchError(f"{stem}: the feature transformation changed since training")
    loaded = rf.load_model(folder, stem, current, n_jobs, expected["input_features"])
    return Candidate(loaded.model, transform)


# ------------------------------------------------------------ pre-declared rules
def supported(row: dict, baseline: dict, rules: dict) -> bool:
    """Does one change deserve a place in the combined candidate?"""
    if row["false_commands"] > baseline["false_commands"] + rules["extra_false_commands_allowed"]:
        return False
    better = row["macro_f1_difference_95"][0] > 0
    smaller = (row["macro_f1"] >= baseline["macro_f1"] - rules["macro_f1_tie"]
               and row["model_bytes"] <= (1 - rules["size_saving"]) * baseline["model_bytes"])
    return bool(better or smaller)


def combine(chosen: list[str], experiments: dict, rows: dict) -> dict:
    """Merge supported changes. Of mirroring and the flag only the better one stays."""
    if {"E5", "E6"} <= set(chosen):
        worse = min(("E5", "E6"), key=lambda e: rows[e]["macro_f1"])
        chosen = [e for e in chosen if e != worse]
    params, transform = {}, {}
    for name in chosen:
        params.update(experiments[name].get("params", {}))
        transform.update(experiments[name].get("transform", {}))
    return {"from": chosen, "params": params, "transform": transform}


def select(rows: dict, rules: dict) -> dict:
    """Smallest, then fastest, among eligible models close to the best macro F1."""
    limit = rows["baseline"]["false_commands"] + rules["extra_false_commands_allowed"]
    eligible = [n for n, r in rows.items()
                if r["accuracy"] >= rules["min_accuracy"]
                and r["macro_f1"] >= rules["min_macro_f1"]
                and r["no_gesture_recall"] >= rules["min_no_gesture_recall"]
                and r["false_commands"] <= limit]
    if not eligible:
        raise rf.ModelError("No model meets the minimum requirements")
    best = max(eligible, key=lambda n: rows[n]["macro_f1"])
    close = [n for n in eligible
             if rows[n]["macro_f1"] >= rows[best]["macro_f1"] - rules["macro_f1_tie"]]
    chosen = min(close, key=lambda n: (rows[n]["model_bytes"], rows[n]["one_hand_median_ms"]))
    return {"eligible": eligible, "best_macro_f1": best, "within_tie": close, "selected": chosen}
