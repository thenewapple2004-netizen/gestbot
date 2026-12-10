"""Random Forest baseline: configuration, training, saving and guarded loading.

Training reads only the training partition. Joblib files can run code when they
are loaded, so load_model accepts only files made here: the checksum and the
compatibility data are checked before the file is unpickled.
"""

from __future__ import annotations

import hashlib
import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import sklearn
from sklearn.ensemble import RandomForestClassifier

from gesturecontrol.dataset import splits
from gesturecontrol.features import normalization as nz

PARAMETERS = ("n_estimators", "criterion", "max_depth", "min_samples_split",
              "min_samples_leaf", "max_features", "bootstrap", "class_weight", "random_state")


class ModelError(RuntimeError):
    """Training data, configuration or a stored model cannot be trusted."""


def load_training_config(path: Path) -> dict:
    return validate_config(json.loads(Path(path).read_text(encoding="utf-8")))


def validate_config(config: dict) -> dict:
    for key in ("name", "version", "params", "n_jobs", "pilot", "labels"):
        if key not in config:
            raise ModelError(f"Configuration lacks '{key}'")
    params = config["params"]
    if set(params) != set(PARAMETERS):
        raise ModelError(f"params must be exactly: {', '.join(PARAMETERS)}")

    def whole(value, least):
        return type(value) is int and value >= least

    checks = {
        "n_estimators": whole(params["n_estimators"], 1),
        "criterion": params["criterion"] in ("gini", "entropy", "log_loss"),
        "max_depth": params["max_depth"] is None or whole(params["max_depth"], 1),
        "min_samples_split": whole(params["min_samples_split"], 2),
        "min_samples_leaf": whole(params["min_samples_leaf"], 1),
        "max_features": params["max_features"] in ("sqrt", "log2", None)
                        or whole(params["max_features"], 1),
        "bootstrap": type(params["bootstrap"]) is bool,
        "class_weight": params["class_weight"] in (None, "balanced", "balanced_subsample"),
        "random_state": whole(params["random_state"], 0),
        "n_jobs": whole(config["n_jobs"], 1),
        "pilot": whole(config["pilot"].get("samples"), 1)
                 and whole(config["pilot"].get("n_estimators"), 1),
        "labels": len(config["labels"]) > 1 and len(set(config["labels"])) == len(config["labels"]),
    }
    wrong = [name for name, ok in checks.items() if not ok]
    if wrong:
        raise ModelError(f"Invalid configuration values: {', '.join(wrong)}")
    return config


def validate_training_data(X: np.ndarray, y: np.ndarray, labels: list[str]) -> None:
    nz.validate_features(X)
    if X.ndim != 2 or y.ndim != 1 or len(X) != len(y) or not len(y):
        raise ModelError("X must be (n, 63) with one label per row")
    missing, unknown = set(labels) - set(y), set(y) - set(labels)
    if missing or unknown:
        raise ModelError(f"Labels differ: missing {sorted(missing)}, unknown {sorted(unknown)}")


def load_training_data(split_folder: Path, features: Path, current: dict, labels: list[str]):
    """(X, y, split record). Only ever asks for the training partition."""
    X, y, _ = splits.load_partition("train", split_folder, features, current)
    with np.load(features / "features.npz") as data:
        if list(data["feature_names"]) != list(nz.FEATURE_NAMES):
            raise ModelError("Feature columns are not in the schema order")
    validate_training_data(X, y, labels)
    record = json.loads((split_folder / "split.json").read_text(encoding="utf-8"))
    return X, y, record


def pilot_indices(y: np.ndarray, size: int, seed: int) -> np.ndarray:
    """A reproducible sample with every label, close to the given proportions."""
    rng = np.random.default_rng(seed)
    chosen = []
    for label in np.unique(y):
        rows = np.flatnonzero(y == label)
        take = min(len(rows), max(1, round(size * len(rows) / len(y))))
        chosen.append(rng.choice(rows, take, replace=False))
    return np.sort(np.concatenate(chosen))


def train(X: np.ndarray, y: np.ndarray, params: dict, n_jobs: int,
          verbose: int = 0) -> RandomForestClassifier:
    model = RandomForestClassifier(**params, n_jobs=n_jobs, verbose=verbose)
    try:
        model.fit(X, y)
    except (ValueError, MemoryError) as error:
        raise ModelError(f"Training failed: {type(error).__name__}: {error}") from error
    except PermissionError as error:
        raise ModelError("Training could not start worker threads (the no-network sandbox "
                         "does not allow them); use n_jobs=1 there") from error
    model.verbose = 0
    return model


def structure(model: RandomForestClassifier) -> dict:
    def spread(values):
        values = np.asarray(values)
        return {"min": int(values.min()), "median": float(np.median(values)),
                "mean": float(values.mean()), "max": int(values.max())}

    trees = [t.tree_ for t in model.estimators_]
    return {"trees": len(trees), "classes": len(model.classes_),
            "features": int(model.n_features_in_),
            "total_nodes": int(sum(t.node_count for t in trees)),
            "total_leaves": int(sum(t.n_leaves for t in trees)),
            "depth": spread([t.max_depth for t in trees]),
            "nodes_per_tree": spread([t.node_count for t in trees])}


def save_model(model: RandomForestClassifier, folder: Path, config: dict, current: dict,
               split_record: dict, training: dict, extra: dict | None = None) -> dict:
    """Write <name>_<version>.joblib and its metadata. Never overwrites."""
    stem = f"{config['name']}_{config['version']}"
    path, sidecar = folder / f"{stem}.joblib", folder / f"{stem}.json"
    if path.exists() or sidecar.exists():
        raise ModelError(f"{stem} already exists; use a new version instead of overwriting")
    folder.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    metadata = {
        "name": config["name"], "version": config["version"], "config": config,
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "features": current,
        "dataset_fingerprints": split_record["inputs"],
        "train_partition_fingerprint": split_record["partition_fingerprints"]["train"],
        "split": {"algorithm": split_record["algorithm"], "config": split_record["config"]},
        "classes": [str(c) for c in model.classes_],
        "versions": {"python": platform.python_version(), "scikit-learn": sklearn.__version__,
                     "joblib": joblib.__version__, "numpy": np.__version__},
        "training": training,
        "model_bytes": path.stat().st_size, "model_sha256": splits.sha256_file(path),
        **(extra or {}),
    }
    # Written last: its presence means the model is complete.
    sidecar.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


class GestureClassifier:
    """A loaded model that refuses inputs it was not made for."""

    def __init__(self, model: RandomForestClassifier, metadata: dict):
        self.model, self.metadata = model, metadata
        self.classes_ = model.classes_

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """(n, classes), columns in the order of classes_. Not calibrated."""
        nz.validate_features(X)
        return self.model.predict_proba(np.atleast_2d(X))

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


def load_model(folder: Path, stem: str, current: dict, n_jobs: int = 1,
               input_features: int = len(nz.FEATURE_NAMES)) -> GestureClassifier:
    """Load a locally trained model. Everything is checked before unpickling."""
    path, sidecar = folder / f"{stem}.joblib", folder / f"{stem}.json"
    if not path.is_file() or not sidecar.is_file():
        raise ModelError(f"Model or metadata missing for {stem}")
    metadata = json.loads(sidecar.read_text(encoding="utf-8"))
    nz.check_compatible(metadata["features"], current)
    if metadata["versions"]["scikit-learn"] != sklearn.__version__:
        raise ModelError("The model was saved with another scikit-learn version")
    if metadata.get("input_features", len(nz.FEATURE_NAMES)) != input_features:
        raise ModelError(f"{stem} takes transformed inputs; use experiments.load_candidate")
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != metadata["model_sha256"]:
        raise ModelError("Model file does not match its recorded checksum")
    model = joblib.load(path)
    if [str(c) for c in model.classes_] != metadata["classes"] \
            or model.n_features_in_ != input_features:
        raise ModelError("Model classes or input size differ from its metadata")
    model.n_jobs = n_jobs  # 1 keeps probability sums in a fixed order
    return GestureClassifier(model, metadata)
