"""Train and compare the candidate models E1-E8 on training and validation only.

The baseline model and its reports are read, never changed. The sealed test
folder is blocked. Private outputs: artifacts/models/experiments/ and
artifacts/results/experiments/task6_v1/. A second run retrains every candidate
and confirms identical probabilities. Exit codes: 0 done, 2 refused.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from gesturecontrol.dataset import splits
from gesturecontrol.evaluation import classification as cl
from gesturecontrol.evaluation.subgroups import hand_details, subgroups
from gesturecontrol.features import normalization as nz
from gesturecontrol.models import experiments as ex
from gesturecontrol.models import random_forest as rf
from gesturecontrol.vision.config import REPOSITORY, load_config

FEATURES = REPOSITORY / "data/processed/landmarks"
SPLITS = REPOSITORY / "data/processed/splits"
MODELS = REPOSITORY / "artifacts/models"
CANDIDATES = MODELS / "experiments"
OUTPUT = REPOSITORY / "artifacts/results/experiments/task6_v1"
BASE_CONFIG = REPOSITORY / "configs/random_forest.json"
PLAN = REPOSITORY / "configs/experiments.json"
BASELINE = "random_forest_baseline_v1"
PAIRS = [("two_up", "peace"), ("two_up_inverted", "peace_inverted"), ("three", "four"),
         ("call", "like"), ("peace", "peace_inverted"), ("stop", "stop_inverted"),
         ("two_up", "two_up_inverted"), ("palm", "stop")]


class Partition:
    """One partition's coordinates, labels and the predicted handedness."""

    def __init__(self, name: str, split_folder: Path, features: Path, current: dict):
        self.X, self.y, references = splits.load_partition(name, split_folder, features, current)
        self.ids = references["instance_id"].to_numpy(str)
        self.groups = references["split_group"].to_numpy(str)
        self.accounting = splits.load_accounting(name, split_folder)
        details = hand_details(self.accounting, features).set_index("instance_id")
        self.details = details.loc[self.ids].reset_index()
        self.handedness = self.details["handedness"].to_numpy(str)
        usable = self.accounting.loc[self.accounting["status"] == "ok", "instance_id"]
        if sorted(self.ids) != sorted(usable):
            raise splits.SplitError(f"The {name} loader did not return exactly its own rows")


def verify_baseline(split_folder: Path, models: Path, current: dict, config: dict) -> dict:
    record = json.loads((split_folder / "split.json").read_text(encoding="utf-8"))
    metadata = json.loads((models / f"{BASELINE}.json").read_text(encoding="utf-8"))
    checks = {
        "checksum": splits.sha256_file(models / f"{BASELINE}.joblib") == metadata["model_sha256"],
        "configuration": metadata["config"] == config,
        "train_partition": metadata["train_partition_fingerprint"]
        == record["partition_fingerprints"]["train"],
        "dataset": metadata["dataset_fingerprints"] == record["inputs"],
    }
    for name in ("train", "validation"):
        checks[f"{name}_file"] = splits.sha256_file(split_folder / splits.FILES[name]) \
            == record["partition_fingerprints"][name]
    if not all(checks.values()):
        raise rf.ModelError(f"Baseline verification failed: {checks}")
    return {**checks, "model_sha256": metadata["model_sha256"]}


def measure(candidate: ex.Candidate, train: Partition, validation: Partition) -> tuple[dict, dict]:
    """Every quality measure of one model, and its validation outputs."""
    classes = [str(c) for c in candidate.classes_]
    probabilities = candidate.predict_proba(validation.X, validation.handedness)
    predicted = np.asarray(classes)[probabilities.argmax(axis=1)]
    metrics = cl.overall(validation.y, probabilities, classes)
    matrix = cl.confusion(validation.y, predicted, classes)
    aware, _ = cl.detection_aware(validation.accounting,
                                  set(validation.ids[predicted == validation.y]))
    trained = np.asarray(classes)[
        candidate.predict_proba(train.X, train.handedness).argmax(axis=1)]
    row = {key: metrics[key] for key in (
        "accuracy", "macro_f1", "balanced_accuracy", "log_loss", "top_2_accuracy")
        if key in metrics}
    row.update({
        "correct": metrics["correct"], "training_accuracy": float((trained == train.y).mean()),
        "detection_aware_accuracy": aware["detection_aware_accuracy"],
        "structure": rf.structure(candidate.model),
    })
    row["gap_points"] = 100 * (row["training_accuracy"] - row["accuracy"])
    table = cl.per_class(validation.y, predicted, classes)
    row["weakest_class"] = str(table["f1"].idxmin())
    row["weakest_f1"] = float(table["f1"].min())
    gesture = validation.y != cl.NO_GESTURE
    row["wrong_gesture_commands"] = int(
        (gesture & (predicted != validation.y) & (predicted != cl.NO_GESTURE)).sum())
    if cl.NO_GESTURE in classes:
        quiet = cl.no_gesture_report(matrix)
        row.update({"no_gesture_precision": float(table.loc[cl.NO_GESTURE, "precision"]),
                    "no_gesture_recall": float(table.loc[cl.NO_GESTURE, "recall"]),
                    "false_commands": quiet["classified_as_a_gesture"],
                    "false_command_rate": quiet["false_activation_rate"]})
    low = (validation.details["handedness_score"].astype(float).to_numpy() < 0.8) & gesture
    row["low_score_gestures"] = int(low.sum())
    row["low_score_gesture_accuracy"] = float((predicted == validation.y)[low].mean()) \
        if low.any() else None
    return row, {"probabilities": probabilities, "predicted": predicted, "f1": table["f1"],
                 "pairs": cl.pair_counts(matrix, PAIRS)}


def train_candidate(name: str, spec: dict, base: dict, train: Partition,
                    validation: Partition, folder: Path, current: dict, record: dict):
    """Fit, save once, reload and confirm the reloaded model predicts the same."""
    transform = ex.full_transform(spec.get("transform"))
    config = {**base, "name": f"random_forest_exp_{name.lower()}", "version": "v1",
              "params": {**base["params"], **spec.get("params", {})}, "transform": transform}
    rf.validate_config(config)
    stem = f"{config['name']}_{config['version']}"
    inputs = ex.apply(train.X, train.handedness, transform)
    start = time.perf_counter()
    model = rf.train(inputs, train.y, config["params"], config["n_jobs"])
    seconds = time.perf_counter() - start
    model.n_jobs = 1
    fresh = ex.Candidate(model, transform).predict_proba(validation.X, validation.handedness)
    existed = (folder / f"{stem}.joblib").exists()
    if not existed:
        rf.save_model(model, folder, config, current, record, {"seconds": round(seconds, 2)},
                      ex.transform_metadata(transform))
    loaded = ex.load_candidate(folder, stem, current)
    if not np.array_equal(fresh, loaded.predict_proba(validation.X, validation.handedness)):
        raise rf.ModelError(f"{stem}: the stored model does not reproduce this training")
    metadata = json.loads((folder / f"{stem}.json").read_text(encoding="utf-8"))
    if metadata["config"] != config:
        raise rf.ModelError(f"{stem} was saved with another configuration; use a new version")
    facts = {"fit_seconds": round(seconds, 2), "model_bytes": metadata["model_bytes"],
             "model_sha256": metadata["model_sha256"], "file": f"{stem}.joblib",
             "input_features": metadata["input_features"], "reproduced": existed,
             "transform_fingerprint": metadata["transform_fingerprint"]}
    return loaded, facts


def latency(candidates: dict, validation: Partition, rounds: int, calls: int) -> dict:
    """Median and p95 of one- and two-hand calls, models taking turns each round."""
    samples = {(name, rows): [] for name in candidates for rows in (1, 2)}
    starts = max(1, min(200, len(validation.X) - 2))

    def call(candidate, index, rows):
        first = index % starts
        candidate.predict_proba(validation.X[first:first + rows],
                                validation.handedness[first:first + rows])

    for candidate in candidates.values():
        for index in range(20):
            call(candidate, index, 1 + index % 2)
    for turn in range(rounds):
        for name, candidate in candidates.items():
            for rows in (1, 2):
                for index in range(calls):
                    start = time.perf_counter_ns()
                    call(candidate, turn * calls + index, rows)
                    samples[name, rows].append((time.perf_counter_ns() - start) / 1e6)
    result = {name: {} for name in candidates}
    for (name, rows), values in samples.items():
        word = "one_hand" if rows == 1 else "two_hand"
        result[name].update({f"{word}_median_ms": float(np.median(values)),
                             f"{word}_p95_ms": float(np.percentile(values, 95))})
    return result


def plot(rows: dict, output: Path) -> None:
    names = list(rows)
    figure, grid = plt.subplots(1, 3, figsize=(13, 4.2))
    for axes, key, title, scale in (
            (grid[0], "macro_f1", "Macro F1 (%)", 100),
            (grid[1], "model_bytes", "Model file (MB)", 1e-6),
            (grid[2], "one_hand_median_ms", "One hand, median ms", 1)):
        values = [rows[n][key] * scale for n in names]
        axes.barh(names, values, color="#2a78d6")
        for position, value in enumerate(values):
            axes.text(value, position, f" {value:.2f}" if scale == 100 else f" {value:.1f}",
                      va="center", fontsize=8)
        axes.invert_yaxis()
        axes.set_title(title, loc="left")
        axes.set_xlim(0, max(values) * 1.18)
        axes.spines[["top", "right"]].set_visible(False)
    figure.tight_layout()
    figure.savefig(output / "comparison.png", dpi=140)
    plt.close(figure)


def run(features: Path, split_folder: Path, models: Path, candidates_folder: Path, output: Path,
        current: dict, base: dict, plan: dict, rounds: int = 10, calls: int = 30) -> dict:
    verification = verify_baseline(split_folder, models, current, base)
    record = json.loads((split_folder / "split.json").read_text(encoding="utf-8"))
    train = Partition("train", split_folder, features, current)
    validation = Partition("validation", split_folder, features, current)
    if set(train.ids) & set(validation.ids) or set(train.groups) & set(validation.groups):
        raise splits.SplitError("Training and validation overlap")
    classes = sorted(base["labels"])

    baseline = rf.load_model(models, BASELINE, current)
    candidates = {"baseline": ex.Candidate(baseline.model, ex.full_transform(None))}
    metadata = baseline.metadata
    facts = {"baseline": {
        "fit_seconds": metadata["training"].get("seconds"),
        "model_bytes": metadata["model_bytes"], "model_sha256": metadata["model_sha256"],
        "file": f"{BASELINE}.joblib", "input_features": 63, "reproduced": True}}
    rows, outputs = {}, {}

    def add(name, change):
        measured, outputs[name] = measure(candidates[name], train, validation)
        rows[name] = {"change": change, **measured, **facts[name], **cl.paired_bootstrap(
            validation.y, outputs["baseline"]["predicted"], outputs[name]["predicted"],
            validation.groups, classes)}
        print(f"{name}: accuracy {rows[name]['accuracy']:.4f}, "
              f"macro F1 {rows[name]['macro_f1']:.4f}", flush=True)

    add("baseline", "63 coordinates, 100 trees")
    for name, spec in plan["experiments"].items():
        candidates[name], facts[name] = train_candidate(
            name, spec, base, train, validation, candidates_folder, current, record)
        add(name, spec["change"])

    support = [n for n in plan["experiments"]
               if ex.supported(rows[n], rows["baseline"], plan["rules"])]
    combined = ex.combine(support, plan["experiments"], rows)
    if len(combined["from"]) >= 2:
        candidates["E8"], facts["E8"] = train_candidate(
            "E8", combined, base, train, validation, candidates_folder, current, record)
        add("E8", "combined: " + " + ".join(combined["from"]))

    for name, values in latency(candidates, validation, rounds, calls).items():
        rows[name].update(values)
    choice = ex.select(rows, plan["rules"])
    chosen = choice["selected"]
    rejection = cl.rejection_table(validation.y, outputs[chosen]["probabilities"], classes,
                                   plan["thresholds"])
    enough = rejection[rejection["correct_gesture_acceptance"]
                       >= plan["min_correct_gesture_acceptance"]]
    summary = {
        "baseline_verification": verification,
        "rows": {"train": len(train.y), "validation": len(validation.y),
                 "validation_groups": len(set(validation.groups))},
        "supported_changes": support, "combined": combined, "selection": choice,
        "provisional_threshold": float(enough["threshold"].max()) if len(enough) else 0.0,
        "models": rows,
    }

    output.mkdir(parents=True, exist_ok=True)
    flat = pd.DataFrame(rows).T.drop(columns=["structure"])
    flat.insert(0, "trees", [rows[n]["structure"]["trees"] for n in flat.index])
    flat.insert(1, "nodes", [rows[n]["structure"]["total_nodes"] for n in flat.index])
    flat.insert(2, "max_depth", [rows[n]["structure"]["depth"]["max"] for n in flat.index])
    flat.to_csv(output / "comparison.csv", index_label="model")
    pd.DataFrame({n: o["f1"] for n, o in outputs.items()}).to_csv(output / "f1_by_class.csv")
    pd.concat([o["pairs"].assign(model=n) for n, o in outputs.items()]).to_csv(
        output / "gesture_pairs.csv", index=False)
    rejection.to_csv(output / f"rejection_{chosen}.csv", index=False)
    cl.rejection_table(validation.y, outputs["baseline"]["probabilities"], classes,
                       plan["thresholds"]).to_csv(output / "rejection_baseline.csv", index=False)
    # Corrected report: gesture-only accuracy now has its own denominator.
    subgroups(validation.y, outputs["baseline"]["predicted"], validation.details).to_csv(
        output / "baseline_subgroup_metrics_v2.csv", index=False)
    (output / "experiment_report.json").write_text(
        json.dumps({**summary, "plan": plan, "base_config": base}, indent=2), encoding="utf-8")
    plot(rows, output)
    if splits.sha256_file(models / f"{BASELINE}.joblib") != verification["model_sha256"]:
        raise rf.ModelError("The baseline model changed")
    return summary


def main() -> int:
    splits.block_sealed_test()
    spec, options = load_config()
    try:
        summary = run(FEATURES, SPLITS, MODELS, CANDIDATES, OUTPUT,
                      nz.feature_metadata(spec, options), rf.load_training_config(BASE_CONFIG),
                      json.loads(PLAN.read_text(encoding="utf-8")))
    except (rf.ModelError, splits.SplitError, nz.SchemaMismatchError) as error:
        print(f"REFUSED: {error}", file=sys.stderr)
        return 2
    print(json.dumps({k: v for k, v in summary.items() if k != "models"}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
