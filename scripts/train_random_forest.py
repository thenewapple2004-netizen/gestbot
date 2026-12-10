"""Train the Random Forest baseline on the training partition only.

    python scripts/train_random_forest.py --pilot   # small smoke run first
    python scripts/train_random_forest.py           # full training and checks

If the model already exists, the full run trains again in memory and confirms
that the result is the same; the stored model is not overwritten.
No validation or test data is requested. Exit codes: 0 ok, 2 refused.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from gesturecontrol.dataset import splits
from gesturecontrol.features import normalization as nz
from gesturecontrol.models import random_forest as rf
from gesturecontrol.utils.resources import memory_mb
from gesturecontrol.vision.config import REPOSITORY, load_config

FEATURES = REPOSITORY / "data/processed/landmarks"
SPLITS = REPOSITORY / "data/processed/splits"
CONFIG = REPOSITORY / "configs/random_forest.json"
MODELS = REPOSITORY / "artifacts/models"
OUTPUT = REPOSITORY / "artifacts/results/models"
COLOR = "#2a78d6"


def timed_training(X, y, params, n_jobs, verbose=0):
    """The fitted model and what the fit cost."""
    before = memory_mb()
    cpu, wall = time.process_time(), time.perf_counter()
    model = rf.train(X, y, params, n_jobs, verbose)
    wall, cpu = time.perf_counter() - wall, time.process_time() - cpu
    after = memory_mb()
    return model, {
        "samples": len(y), "n_jobs": n_jobs, "seconds": round(wall, 2),
        "cpu_seconds": round(cpu, 2), "average_busy_cores": round(cpu / wall, 2),
        "logical_processors": os.cpu_count(), "memory_before_mb": before["current"],
        "memory_after_mb": after["current"], "peak_memory_mb": after["peak"],
    }


def check_predictions(classifier: rf.GestureClassifier, X: np.ndarray, labels: list[str]) -> dict:
    probabilities = classifier.predict_proba(X)
    predicted = classifier.predict(X)
    return {
        "inputs": len(X), "probability_shape": list(probabilities.shape),
        "finite": bool(np.isfinite(probabilities).all()),
        "largest_sum_error": float(np.abs(probabilities.sum(axis=1) - 1).max()),
        "predictions_are_known_classes": bool(set(predicted) <= set(classifier.classes_)),
        "classes_as_configured": list(classifier.classes_) == sorted(labels),
        "columns_match_classes": bool((predicted == classifier.model.predict(X)).all()),
    }


def predictions_ok(checks: dict, labels: list[str]) -> bool:
    return (checks["finite"] and checks["largest_sum_error"] < 1e-9
            and checks["probability_shape"][1] == len(labels)
            and checks["predictions_are_known_classes"] and checks["classes_as_configured"]
            and checks["columns_match_classes"])


def pilot(X, y, record, config, current) -> dict:
    rows = rf.pilot_indices(y, config["pilot"]["samples"], config["params"]["random_state"])
    params = {**config["params"], "n_estimators": config["pilot"]["n_estimators"]}
    model, cost = timed_training(X[rows], y[rows], params, config["n_jobs"])
    sample = X[rows][:200]
    with tempfile.TemporaryDirectory() as folder:
        small = {**config, "name": "pilot", "params": params}
        metadata = rf.save_model(model, Path(folder), small, current, record, cost)
        loaded = rf.load_model(Path(folder), f"pilot_{config['version']}", current)
        checks = check_predictions(loaded, sample, config["labels"])
        model.n_jobs = 1
        checks["same_after_reload"] = bool(
            np.array_equal(model.predict_proba(sample), loaded.predict_proba(sample)))
    return {"passed": predictions_ok(checks, config["labels"]) and checks["same_after_reload"],
            "samples": len(rows), "classes": len(set(y[rows])),
            "smallest_class": int(pd.Series(y[rows]).value_counts().min()),
            "structure": rf.structure(model), "cost": cost,
            "model_bytes": metadata["model_bytes"], "checks": checks}


def _save(figure, path: Path) -> None:
    for axes in figure.axes:
        axes.spines[["top", "right"]].set_visible(False)
    figure.tight_layout()
    figure.savefig(path, dpi=140)
    plt.close(figure)


def diagnostics(model, output: Path) -> pd.DataFrame:
    """Tree shapes and impurity-based importance (exploratory only)."""
    depths = [t.tree_.max_depth for t in model.estimators_]
    nodes = [t.tree_.node_count for t in model.estimators_]
    for values, title, name, bins in (
            (depths, "Depth of the 100 trees", "tree_depths.png",
             np.arange(min(depths), max(depths) + 2) - 0.5),
            (nodes, "Nodes per tree", "tree_nodes.png", 20)):
        figure, axes = plt.subplots(figsize=(7, 4))
        axes.hist(values, bins=bins, color=COLOR, edgecolor="white")
        axes.set_title(title, loc="left")
        axes.set_ylabel("trees")
        _save(figure, output / name)
    importance = pd.DataFrame({"feature": nz.FEATURE_NAMES,
                               "importance": model.feature_importances_})
    importance.to_csv(output / "feature_importance_exploratory.csv", index=False)
    figure, axes = plt.subplots(figsize=(12, 4))
    axes.bar(importance["feature"], importance["importance"], color=COLOR)
    axes.tick_params(axis="x", rotation=90, labelsize=6)
    axes.set_title("Impurity-based importance, training data (exploratory)", loc="left")
    _save(figure, output / "feature_importance.png")
    return importance


def root_example(model) -> dict:
    """The first split of the first tree, as a worked example."""
    tree = model.estimators_[0].tree_
    left, right = tree.children_left[0], tree.children_right[0]
    weights = tree.weighted_n_node_samples
    after = (weights[left] * tree.impurity[left] + weights[right] * tree.impurity[right]) / weights[0]
    return {"feature": nz.FEATURE_NAMES[tree.feature[0]], "threshold": float(tree.threshold[0]),
            "samples": [float(weights[i]) for i in (0, left, right)],
            "gini": [float(tree.impurity[i]) for i in (0, left, right)],
            "gini_after": float(after), "decrease": float(tree.impurity[0] - after)}


def full(X, y, record, config, current, models: Path, output: Path) -> dict:
    model, cost = timed_training(X, y, config["params"], config["n_jobs"], verbose=1)
    stem = f"{config['name']}_{config['version']}"
    model.n_jobs = 1
    sample = X[rf.pilot_indices(y, 500, 0)]
    expected = model.predict_proba(sample)
    existed = (models / f"{stem}.joblib").exists()
    if not existed:
        model.n_jobs = config["n_jobs"]
        rf.save_model(model, models, config, current, record,
                      {**cost, "structure": rf.structure(model)})
    loaded = rf.load_model(models, stem, current)
    if loaded.metadata["config"] != config \
            or loaded.metadata["train_partition_fingerprint"] \
            != record["partition_fingerprints"]["train"]:
        raise rf.ModelError("The stored model was made with another configuration or split")
    checks = check_predictions(loaded, sample, config["labels"])
    checks["identical_to_freshly_trained"] = bool(
        np.array_equal(expected, loaded.predict_proba(sample)))
    checks["identical_after_second_load"] = bool(np.array_equal(
        loaded.predict_proba(sample), rf.load_model(models, stem, current).predict_proba(sample)))
    model.n_jobs = 1
    output.mkdir(parents=True, exist_ok=True)
    importance = diagnostics(loaded.model, output)
    report = {
        "stored_model": "confirmed by retraining" if existed else "saved",
        "model_file": f"{stem}.joblib", "model_bytes": loaded.metadata["model_bytes"],
        "model_sha256": loaded.metadata["model_sha256"], "cost": cost,
        "structure": rf.structure(loaded.model), "checks": checks,
        # Resubstitution only: says nothing about unseen hands.
        "training_accuracy_resubstitution": float((loaded.predict(X) == y).mean()),
        "importance_top10_exploratory": importance.nlargest(10, "importance")
        .set_index("feature")["importance"].round(4).to_dict(),
        "root_of_first_tree": root_example(loaded.model),
    }
    report["passed"] = (predictions_ok(checks, config["labels"])
                        and checks["identical_to_freshly_trained"]
                        and checks["identical_after_second_load"])
    return report


def run(arguments, current: dict, features: Path, split_folder: Path, config: dict,
        models: Path, output: Path) -> dict:
    X, y, record = rf.load_training_data(split_folder, features, current, config["labels"])
    data = {"X_shape": list(X.shape), "y_length": len(y), "classes": len(set(y)),
            "finite": bool(np.isfinite(X).all()), "wrist_zero": bool((X[:, :3] == 0).all()),
            "train_partition_fingerprint": record["partition_fingerprints"]["train"]}
    output.mkdir(parents=True, exist_ok=True)
    pilot_path = output / "pilot_report.json"
    if arguments.pilot:
        report = {"data": data, "config": config, **pilot(X, y, record, config, current)}
        pilot_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        return report
    passed = json.loads(pilot_path.read_text(encoding="utf-8")) if pilot_path.exists() else {}
    if not passed.get("passed") or passed.get("config") != config \
            or passed["data"]["train_partition_fingerprint"] \
            != data["train_partition_fingerprint"]:
        raise rf.ModelError("Run the pilot (--pilot) successfully for this configuration first")
    report = {"data": data, **full(X, y, record, config, current, models, output)}
    (output / "training_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pilot", action="store_true", help="small smoke run only")
    arguments = parser.parse_args()
    spec, options = load_config()
    try:
        report = run(arguments, nz.feature_metadata(spec, options), FEATURES, SPLITS,
                     rf.load_training_config(CONFIG), MODELS, OUTPUT)
    except (rf.ModelError, splits.SplitError, nz.SchemaMismatchError) as error:
        print(f"REFUSED: {error}", file=sys.stderr)
        return 2
    print(json.dumps(report, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
