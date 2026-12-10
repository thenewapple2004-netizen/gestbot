"""Evaluate the saved Random Forest on the validation partition. No training.

The sealed test folder is blocked for this whole process. Private outputs:
artifacts/results/evaluation/baseline_v1/. Exit codes: 0 done, 2 refused.
"""

from __future__ import annotations

import json
import platform
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn

from gesturecontrol.dataset import splits
from gesturecontrol.evaluation import classification as cl
from gesturecontrol.evaluation.subgroups import hand_details, subgroups
from gesturecontrol.features import normalization as nz
from gesturecontrol.models import random_forest as rf
from gesturecontrol.vision.config import REPOSITORY, load_config

FEATURES = REPOSITORY / "data/processed/landmarks"
SPLITS = REPOSITORY / "data/processed/splits"
MODELS = REPOSITORY / "artifacts/models"
TRAINING = REPOSITORY / "artifacts/results/models/training_report.json"
OUTPUT = REPOSITORY / "artifacts/results/evaluation/baseline_v1"
STEM = "random_forest_baseline_v1"
PAIRS = [("peace", "peace_inverted"), ("stop", "stop_inverted"), ("two_up", "two_up_inverted"),
         ("palm", "stop"), ("like", "dislike"), ("three", "three2")]
COLORS = ("#2a78d6", "#1baf7a")


def timing(call, repeats: int, warmup: int) -> dict:
    for _ in range(warmup):
        call()
    samples = []
    for _ in range(repeats):
        start = time.perf_counter_ns()
        call()
        samples.append((time.perf_counter_ns() - start) / 1e6)
    return {"repeats": repeats, "mean_ms": float(np.mean(samples)),
            "median_ms": float(np.median(samples)), "p95_ms": float(np.percentile(samples, 95))}


def benchmark(models: Path, current: dict, X: np.ndarray, jobs=(1, 2),
              scale: float = 1.0) -> dict:
    """Classifier only: no camera, no MediaPipe."""
    loads = []
    for _ in range(max(2, int(5 * scale))):
        start = time.perf_counter()
        rf.load_model(models, STEM, current)
        loads.append(time.perf_counter() - start)
    result = {"load_seconds": {"median": float(np.median(loads)), "max": float(max(loads))},
              "processor": platform.processor(), "latency": []}
    for n_jobs in jobs:
        classifier = rf.load_model(models, STEM, current, n_jobs=n_jobs)
        for rows, repeats in ((1, 300), (2, 300), (100, 100), (1000, 30)):
            if rows > len(X):
                continue
            batch = X[:rows]
            for method in ("predict", "predict_proba"):
                result["latency"].append({
                    "n_jobs": n_jobs, "rows": rows, "method": method,
                    **timing(lambda: getattr(classifier, method)(batch),
                             max(3, int(repeats * scale)), max(1, int(30 * scale)))})
    return result


def _save(figure, path: Path) -> None:
    figure.tight_layout()
    figure.savefig(path, dpi=140)
    plt.close(figure)


def plot_confusion(matrix: pd.DataFrame, title: str, path: Path, normalized: bool) -> None:
    figure, axes = plt.subplots(figsize=(11, 9.5))
    scale = matplotlib.colors.LinearSegmentedColormap.from_list(
        "blue", ["#fcfcfb", "#9ec3f0", "#2a78d6", "#0d3b6e"])
    values = matrix.to_numpy()
    image = axes.imshow(values, cmap=scale, vmin=0, vmax=1 if normalized else values.max())
    ticks = range(len(matrix))
    axes.set_xticks(ticks, matrix.columns, rotation=60, ha="right", fontsize=8)
    axes.set_yticks(ticks, matrix.index, fontsize=8)
    axes.set_xlabel("predicted")
    axes.set_ylabel("true")
    for (row, column), value in np.ndenumerate(values):
        if value >= (0.005 if normalized else 1):
            text = f"{100 * value:.0f}" if normalized else f"{int(value)}"
            axes.text(column, row, text, ha="center", va="center", fontsize=6,
                      color="white" if value > image.norm.vmax * 0.5 else "#222222")
    axes.set_title(title, loc="left")
    figure.colorbar(image, ax=axes, shrink=0.8)
    _save(figure, path)


def plot_classes(table: pd.DataFrame, output: Path) -> None:
    ordered = table.sort_values("f1")
    figure, axes = plt.subplots(figsize=(8, 7))
    bars = axes.barh(ordered.index, ordered["f1"], color=COLORS[0])
    axes.bar_label(bars, fmt="%.3f", fontsize=8, padding=2)
    axes.set_xlim(0, 1.08)
    axes.set_title("F1-score by class, validation", loc="left")
    axes.spines[["top", "right"]].set_visible(False)
    _save(figure, output / "f1_by_class.png")

    positions = np.arange(len(table))
    figure, axes = plt.subplots(figsize=(13, 4.8))
    for offset, column, color in ((-0.2, "precision", COLORS[0]), (0.2, "recall", COLORS[1])):
        axes.bar(positions + offset, table[column], 0.38, color=color, label=column)
    axes.set_xticks(positions, table.index, rotation=60, ha="right", fontsize=8)
    axes.set_ylim(0, 1.12)
    axes.legend(frameon=False, ncols=2, loc="upper left")
    axes.set_title("Precision and recall by class, validation", loc="left")
    axes.spines[["top", "right"]].set_visible(False)
    _save(figure, output / "precision_recall.png")


def evaluate(features: Path, split_folder: Path, models: Path, output: Path, current: dict,
             training_accuracy: float, jobs=(1, 2), scale: float = 1.0) -> dict:
    record = json.loads((split_folder / "split.json").read_text(encoding="utf-8"))
    classifier = rf.load_model(models, STEM, current)
    metadata, model_file = classifier.metadata, models / f"{STEM}.joblib"
    if metadata["train_partition_fingerprint"] != record["partition_fingerprints"]["train"] \
            or metadata["dataset_fingerprints"] != record["inputs"]:
        raise rf.ModelError("The model was not trained on this split")

    def refuse(*_args, **_kwargs):
        raise rf.ModelError("Evaluation must not fit the classifier")

    classifier.model.fit = refuse
    X, y, references = splits.load_partition("validation", split_folder, features, current)
    accounting = splits.load_accounting("validation", split_folder)
    classes = [str(c) for c in classifier.classes_]
    probabilities = classifier.predict_proba(X)
    predicted = classifier.predict(X).astype(str)

    ids = references["instance_id"].to_numpy(str)
    details = hand_details(accounting, features).set_index("instance_id").loc[ids].reset_index()
    metrics = cl.overall(y, probabilities, classes)
    matrix = cl.confusion(y, predicted, classes)
    classes_table = cl.per_class(y, predicted, classes)
    aware, aware_table = cl.detection_aware(accounting, set(ids[predicted == y]))
    order = np.argsort(-probabilities, axis=1, kind="stable")
    rows = np.arange(len(y))
    predictions = references.assign(
        true=y, predicted=predicted, correct=predicted == y,
        probability_predicted=probabilities.max(axis=1),
        probability_true=probabilities[rows, np.searchsorted(classes, y)],
        second_choice=np.asarray(classes)[order[:, 1]])

    summary = {
        "model": STEM, "model_sha256": metadata["model_sha256"],
        "partition": "validation",
        "partition_fingerprint": record["partition_fingerprints"]["validation"],
        "classes": classes, "metrics": metrics,
        "confidence_intervals": cl.group_bootstrap(
            y, predicted, references["split_group"].to_numpy(str), classes),
        "generalization": {
            "training_accuracy": training_accuracy,
            "validation_accuracy": metrics["accuracy"],
            "gap_percentage_points": 100 * (training_accuracy - metrics["accuracy"])},
        "no_gesture": cl.no_gesture_report(matrix),
        "detection_aware": aware,
        "versions": {"python": platform.python_version(), "scikit-learn": sklearn.__version__},
    }
    summary["no_gesture"]["annotated_no_gesture_hands_not_detected"] = int(
        ((accounting["label"] == cl.NO_GESTURE) & (accounting["status"] != "ok")).sum())

    output.mkdir(parents=True, exist_ok=True)
    classes_table.to_csv(output / "classification_report.csv")
    matrix.to_csv(output / "confusion_matrix.csv")
    cl.row_normalized(matrix).to_csv(output / "confusion_matrix_normalized.csv")
    cl.error_pairs(matrix).to_csv(output / "error_pairs.csv", index=False)
    cl.pair_counts(matrix, PAIRS).to_csv(output / "gesture_pairs.csv", index=False)
    aware_table.to_csv(output / "detection_aware_by_class.csv")
    predictions.to_csv(output / "validation_predictions.csv", index=False)
    subgroups(y, predicted, details).to_csv(output / "subgroup_metrics.csv", index=False)
    plot_confusion(matrix, "Confusion matrix, validation (hands)",
                   output / "confusion_matrix.png", False)
    plot_confusion(cl.row_normalized(matrix), "Row-normalized, validation (% of true label)",
                   output / "confusion_matrix_normalized.png", True)
    plot_classes(classes_table, output)
    speed = benchmark(models, current, X, jobs, scale)
    (output / "inference_benchmark.json").write_text(json.dumps(speed, indent=2), encoding="utf-8")
    if splits.sha256_file(model_file) != metadata["model_sha256"]:
        raise rf.ModelError("The model file changed during evaluation")
    (output / "evaluation_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> int:
    splits.block_sealed_test()
    spec, options = load_config()
    try:
        training = json.loads(TRAINING.read_text(encoding="utf-8"))
        summary = evaluate(FEATURES, SPLITS, MODELS, OUTPUT, nz.feature_metadata(spec, options),
                           training["training_accuracy_resubstitution"])
    except (rf.ModelError, splits.SplitError, nz.SchemaMismatchError) as error:
        print(f"REFUSED: {error}", file=sys.stderr)
        return 2
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
