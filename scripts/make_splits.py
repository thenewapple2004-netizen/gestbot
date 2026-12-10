"""Create (or re-confirm) the frozen train/validation/test split and report on it.

Only counts are reported; no feature values of any partition are explored.
Private outputs: data/processed/splits/ and artifacts/results/splits/.
Exit codes: 0 done, 1 a check failed, 2 refused (incompatible or altered inputs).
"""

from __future__ import annotations

import json
import platform
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from gesturecontrol.dataset import splits
from gesturecontrol.features import normalization as nz
from gesturecontrol.vision.config import REPOSITORY, load_config

PROCESSED = REPOSITORY / "data/processed"
FEATURES = PROCESSED / "landmarks"
SPLITS = PROCESSED / "splits"
OUTPUT = REPOSITORY / "artifacts/results/splits"
CONFIG = REPOSITORY / "configs/split.json"
COLORS = ("#2a78d6", "#1baf7a", "#eda100")  # validated categorical set


def accounting(hands: pd.DataFrame, assignment: dict) -> dict[str, pd.DataFrame]:
    """Aggregate counts per partition. No identifiers and no feature values."""
    hands = hands.assign(partition=hands["split_group"].map(assignment),
                         ok=hands["status"] == "ok", size_band=splits.size_bands(hands))
    totals = {}
    for name, part in hands.groupby("partition"):
        usable = part[part["ok"]]
        gestures = usable.loc[usable["label"] != "no_gesture", "label"].value_counts()
        totals[name] = {
            "valid_features": len(usable), "annotated_hands": len(part),
            "failed_extractions": int((~part["ok"]).sum()),
            "success_rate": len(usable) / len(part), "images": part["image_id"].nunique(),
            "participants": part["participant_id"].nunique(),
            "split_groups": part["split_group"].nunique(),
            "participants_with_features": usable["participant_id"].nunique(),
            "split_groups_with_features": usable["split_group"].nunique(),
            "gesture_largest_over_smallest": gestures.max() / gestures.min(),
            "no_gesture_share": float((usable["label"] == "no_gesture").mean()),
        }
    totals = pd.DataFrame(totals)[list(splits.PARTITIONS)]
    labels = hands.groupby(["label", "partition"]).agg(annotated=("ok", "size"), valid=("ok", "sum"))
    labels["share_of_partition"] = labels["valid"] / labels.groupby("partition")["valid"].transform("sum")
    labels["share_of_label"] = labels["valid"] / labels.groupby("label")["valid"].transform("sum")
    labels["success_rate"] = labels["valid"] / labels["annotated"]
    sizes = hands.groupby(["size_band", "partition"]).agg(annotated=("ok", "size"),
                                                         valid=("ok", "sum"))
    sizes["share_of_annotated"] = sizes["annotated"] / sizes.groupby(
        "partition")["annotated"].transform("sum")
    sizes["success_rate"] = sizes["valid"] / sizes["annotated"]
    return {"partitions": totals, "labels": labels, "sizes": sizes,
            "group_sizes": hands.groupby(["partition", "split_group"]).size()}


def _save(figure, path: Path) -> None:
    for axes in figure.axes:
        axes.spines[["top", "right"]].set_visible(False)
    figure.tight_layout()
    figure.savefig(path, dpi=140)
    plt.close(figure)


def _grouped(axes, table: pd.DataFrame, fmt: str | None = None) -> None:
    positions = np.arange(len(table))
    for offset, name, color in zip((-0.27, 0, 0.27), splits.PARTITIONS, COLORS):
        bars = axes.bar(positions + offset, table[name], 0.25, color=color, label=name)
        if fmt:
            axes.bar_label(bars, fmt=fmt, fontsize=8)
    axes.set_xticks(positions, table.index)
    axes.legend(frameon=False, ncols=3)


def plot(tables: dict, output: Path) -> None:
    totals = tables["partitions"]
    shares = totals.loc[["valid_features", "annotated_hands", "images", "split_groups"]]
    shares = 100 * shares.div(shares.sum(axis=1), axis=0).astype(float)
    figure, axes = plt.subplots(figsize=(8.5, 4.4))
    _grouped(axes, shares, "%.1f")
    axes.set_ylim(0, 85)
    axes.set_title("Partition proportions (%)", loc="left")
    _save(figure, output / "proportions.png")

    figure, axes = plt.subplots(figsize=(13, 4.8))
    _grouped(axes, 100 * tables["labels"]["share_of_partition"].unstack())
    axes.tick_params(axis="x", rotation=60, labelsize=8)
    axes.set_title("Label share within each partition, valid features (%)", loc="left")
    _save(figure, output / "class_distribution.png")

    sizes = tables["group_sizes"]
    edges = [1, 2, 3, 5, 9, 17, 33, 65, np.inf]
    names = ["1", "2", "3-4", "5-8", "9-16", "17-32", "33-64", "65+"]
    counts = pd.DataFrame({name: pd.cut(sizes.loc[name], edges, right=False, labels=names)
                           .value_counts().reindex(names) for name in splits.PARTITIONS})
    figure, axes = plt.subplots(figsize=(10, 4.4))
    _grouped(axes, counts)
    axes.set_yscale("log")
    axes.set_xlabel("annotated hands in the split group")
    axes.set_title("Number of split groups by size (log scale)", loc="left")
    _save(figure, output / "groups.png")

    success = (100 * totals.loc["success_rate"]).astype(float)
    figure, axes = plt.subplots(figsize=(6, 4))
    bars = axes.bar(success.index, success, color=COLORS[0])
    axes.bar_label(bars, fmt="%.1f", fontsize=9)
    axes.set_ylim(0, 100)
    axes.set_title("Detection success by partition (%)", loc="left")
    _save(figure, output / "success.png")


def run(processed: Path, features: Path, folder: Path, output: Path, config: dict,
        current: dict) -> dict:
    manifest = pd.read_csv(processed / "hand_manifest.csv",
                           dtype={"split_group": str, "flags": str, "reasons": str,
                                  "instance_id": str, "image_id": str, "participant_id": str})
    metadata = json.loads((features / "metadata.json").read_text(encoding="utf-8"))
    nz.check_compatible(metadata["features"], current)
    if metadata["fingerprints"]["manifest_sha256"] != splits.sha256_file(
            processed / "hand_manifest.csv"):
        raise splits.SplitError("The manifest changed since the features were extracted")
    ledger = pd.read_csv(features / "ledger.csv", usecols=["instance_id", "status"],
                         dtype={"instance_id": str})
    with np.load(features / "features.npz") as data:
        hands = splits.build_table(manifest, ledger, data["instance_id"], data["labels"])
    reserved = set(json.loads((processed / "benchmark_groups.json").read_text()))
    assignment = splits.assign_groups(hands, reserved, config["ratios"], config["seed"])
    tables = splits.partition_tables(hands, assignment)
    checks = splits.verify(hands, tables, reserved)
    if not splits.passed(checks):
        raise AssertionError(json.dumps(checks))
    record = {
        "algorithm": splits.ALGORITHM, "config": config,
        "inputs": {name: splits.sha256_file(path) for name, path in (
            ("hand_manifest.csv", processed / "hand_manifest.csv"),
            ("benchmark_groups.json", processed / "benchmark_groups.json"),
            ("features.npz", features / "features.npz"),
            ("ledger.csv", features / "ledger.csv"))},
        "features": metadata["features"], "extraction_run": metadata["fingerprints"],
        "reserved_groups": sorted(reserved),
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "pandas": pd.__version__, "matplotlib": matplotlib.__version__},
    }
    existed = (folder / "split.json").exists()
    stored = splits.freeze(folder, tables, record)
    report = accounting(hands, assignment)
    output.mkdir(parents=True, exist_ok=True)
    for name in ("partitions", "labels", "sizes"):
        report[name].to_csv(output / f"{name}.csv")
    plot(report, output)
    summary = {"split": "confirmed unchanged" if existed else "created and frozen",
               "checks": checks, "reserved_groups": len(reserved),
               "partition_fingerprints": stored["partition_fingerprints"],
               "partitions": json.loads(report["partitions"].to_json())}
    (output / "report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> int:
    spec, options = load_config()
    try:
        summary = run(PROCESSED, FEATURES, SPLITS, OUTPUT, json.loads(CONFIG.read_text()),
                      nz.feature_metadata(spec, options))
    except (splits.SplitError, nz.SchemaMismatchError) as error:
        print(f"REFUSED: {error}", file=sys.stderr)
        return 2
    except AssertionError as error:
        print(f"CHECK FAILED, nothing written: {error}", file=sys.stderr)
        return 1
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
