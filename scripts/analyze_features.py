"""Analyse the finished feature dataset: tables, a report and figures.

Refuses to run until the full extraction has finished and passed its checks.
Detailed feature statistics use only the benchmark (development) split groups.
Outputs are private (artifacts/results/feature_analysis/). Nothing is modified.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from gesturecontrol.dataset import landmarks
from gesturecontrol.evaluation import feature_analysis as fa
from gesturecontrol.features import normalization as nz
from gesturecontrol.vision.config import REPOSITORY, load_config

PROCESSED = REPOSITORY / "data/processed"
FEATURES = PROCESSED / "landmarks"
OUTPUT = REPOSITORY / "artifacts/results/feature_analysis"
COLORS = ("#2a78d6", "#1baf7a", "#eda100")  # validated categorical set


def _finish(figure, path: Path) -> None:
    figure.tight_layout()
    figure.savefig(path, dpi=140)
    plt.close(figure)


def _clean(axes) -> None:
    axes.spines[["top", "right"]].set_visible(False)


def plot_correlation(matrix: pd.DataFrame, folder: Path) -> None:
    figure, axes = plt.subplots(figsize=(12, 10.5))
    # Diverging: two hues with a neutral middle, fixed at -1..1.
    scale = matplotlib.colors.LinearSegmentedColormap.from_list(
        "diverging", ["#2a78d6", "#f0efec", "#d9534f"])
    image = axes.imshow(matrix.to_numpy(), cmap=scale, vmin=-1, vmax=1)
    ticks = range(len(matrix))
    axes.set_xticks(ticks, matrix.columns, rotation=90, fontsize=6)
    axes.set_yticks(ticks, matrix.index, fontsize=6)
    axes.set_title("Feature correlation, development groups (constant features left out)",
                   loc="left")
    figure.colorbar(image, ax=axes, shrink=0.8, label="Pearson r")
    _finish(figure, folder / "correlation.png")


def plot_distributions(X: np.ndarray, folder: Path) -> None:
    figure, grid = plt.subplots(4, 3, figsize=(9, 9))
    for axes, name in zip(grid.ravel(), fa.REPRESENTATIVE):
        index = nz.FEATURE_NAMES.index(name)
        axes.hist(X[:, index], bins=50, color=COLORS[index % 3])
        axes.set_title(f"{name} ({nz.LANDMARK_NAMES[index // 3]})", fontsize=9)
        axes.tick_params(labelsize=7)
        _clean(axes)
    figure.suptitle("Fingertip features, development groups (palm units)", fontsize=10)
    _finish(figure, folder / "distributions.png")


def plot_variance(stats: pd.DataFrame, folder: Path) -> None:
    figure, axes = plt.subplots(figsize=(12, 4.2))
    positions = np.arange(len(stats))
    for axis, (name, color) in enumerate(zip("xyz", COLORS)):
        axes.bar(positions[axis::3], stats["variance"].iloc[axis::3], color=color, label=name)
    axes.set_xticks(positions, stats["feature"], rotation=90, fontsize=6)
    axes.set_ylabel("variance (palm units squared)")
    axes.set_title("Feature variance, development groups (wrist is zero by design)", loc="left")
    axes.legend(frameon=False)
    _clean(axes)
    _finish(figure, folder / "variance.png")


def plot_classes(table: pd.DataFrame, folder: Path) -> None:
    positions = np.arange(len(table))
    figure, axes = plt.subplots(figsize=(11, 4.8))
    for offset, column, color in ((-0.21, "before", COLORS[0]), (0.21, "after", COLORS[1])):
        axes.bar(positions + offset, table[column], 0.4, color=color,
                 label=f"{column} extraction")
    axes.set_xticks(positions, table.index, rotation=60, ha="right", fontsize=8)
    axes.set_ylabel("hands")
    axes.set_title("Class distribution before and after extraction", loc="left")
    axes.legend(frameon=False)
    _clean(axes)
    _finish(figure, folder / "class_distribution.png")


def plot_success(table: pd.DataFrame, folder: Path) -> None:
    success = (100 * (1 - table["failure_rate"])).sort_values()
    figure, axes = plt.subplots(figsize=(8, 7))
    bars = axes.barh(success.index, success, color=COLORS[0])
    axes.bar_label(bars, fmt="%.1f", fontsize=8, padding=2)
    axes.set_xlim(0, 105)
    axes.set_xlabel("% of annotated hands with a feature vector")
    axes.set_title("Detection success by label (not classification accuracy)", loc="left")
    _clean(axes)
    _finish(figure, folder / "success_by_label.png")


def plot_bars(series: pd.Series, title: str, label: str, path: Path, fmt: str = "%d") -> None:
    figure, axes = plt.subplots(figsize=(7.5, 4.2))
    bars = axes.bar([str(i) for i in series.index], series.to_numpy(), color=COLORS[0])
    axes.bar_label(bars, fmt=fmt, fontsize=9)
    axes.set_ylabel(label)
    axes.set_title(title, loc="left")
    _clean(axes)
    _finish(figure, path)


def plot_handedness(table: pd.DataFrame, scores: pd.Series, folder: Path) -> None:
    figure, (left, right) = plt.subplots(1, 2, figsize=(12, 7), width_ratios=(3, 2))
    positions = np.arange(len(table))
    for offset, side, color in ((-0.21, "Left", COLORS[0]), (0.21, "Right", COLORS[1])):
        if side in table:
            left.barh(positions + offset, table[side], 0.4, color=color, label=side)
    left.set_yticks(positions, table.index, fontsize=8)
    left.invert_yaxis()
    left.legend(frameon=False)
    left.set_title("Predicted handedness by label", loc="left")
    right.hist(scores, bins=50, color=COLORS[0])
    right.set_yscale("log")
    right.set_title("Handedness score (log count)", loc="left")
    for axes in (left, right):
        _clean(axes)
    _finish(figure, folder / "handedness.png")


def analyse(folder: Path, manifest: pd.DataFrame, current: dict, output: Path) -> dict:
    included = int((manifest["status"] == "include").sum())
    fa.require_complete(folder, included)  # before anything else is read
    data = fa.load(folder)
    X, metadata, ledger = data["features"], data["metadata"], data["ledger"]
    hands = fa.describe_hands(ledger, manifest)

    # Detailed feature exploration uses only the reserved development groups, so
    # that hands of a future test set cannot influence any modelling decision.
    development = metadata["in_benchmark_group"].to_numpy(bool)
    D = X[development]
    stats = fa.feature_statistics(D)
    stats["near_constant"] = (stats["std"] < fa.NEAR_CONSTANT_STD) & ~stats["constant"]
    matrix, high = fa.correlation(D)
    classes = fa.class_table(ledger)
    sides = fa.handedness(ledger)
    summary = {
        "integrity": fa.integrity(data, manifest),
        "geometry": fa.geometry_checks(X),
        "sources": fa.source_checks(folder, data),
        "source_duplicates": fa.source_duplicates(data),
        "schema_and_leakage": fa.separation(data, current),
        "development_rows": int(development.sum()),
        "development_split_groups": int(metadata.loc[development, "split_group"].nunique()),
        "constant_features": stats.loc[stats["constant"], "feature"].tolist(),
        "unexpected_constant_features": stats.loc[
            stats["constant"] & ~stats["expected_constant"], "feature"].tolist(),
        "near_constant_features": stats.loc[stats["near_constant"], "feature"].tolist(),
        "pairs_with_abs_correlation_at_least_0_95": len(high),
        "highest_correlated_pairs": high[:20],
        "imbalance": fa.imbalance(classes),
        "retention": fa.retention(ledger),
        "handedness": metadata["handedness"].value_counts().to_dict(),
        "handedness_score": fa.handedness_scores(metadata),
        "status": ledger["status"].value_counts().to_dict(),
        "failure_reasons": ledger.loc[ledger["status"] != "ok", "reason"].value_counts().to_dict(),
    }
    output.mkdir(parents=True, exist_ok=True)
    tables = {
        "feature_statistics_development": stats.set_index("feature"), "classes": classes,
        "success_by_size": fa.success_by(hands, "size_band"),
        "success_by_image_hands": fa.success_by(hands, "image_hands"),
        "success_by_role": fa.success_by(hands, "hand_role"),
        "failure_reasons_by_label": fa.reasons_by(hands, "label"),
        "failure_reasons_by_size": fa.reasons_by(hands, "size_band"),
        "failure_reasons_by_image_hands": fa.reasons_by(hands, "image_hands"),
        "quality_flags": fa.flag_table(ledger), "handedness_by_label": sides,
    }
    for name, table in tables.items():
        table.to_csv(output / f"{name}.csv")
    matrix.to_csv(output / "correlation_development.csv")
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    plot_correlation(matrix, output)
    plot_distributions(D, output)
    plot_variance(stats, output)
    plot_classes(classes, output)
    plot_success(classes, output)
    plot_bars(100 * tables["success_by_size"]["success_rate"],
              "Extraction success by shorter box side (px)", "% extracted",
              output / "success_by_size.png", "%.1f")
    plot_bars(pd.Series(summary["failure_reasons"]), "Why hands have no features", "hands",
              output / "failure_reasons.png")
    plot_handedness(sides, metadata["handedness_score"], output)
    return summary


def main() -> int:
    manifest = pd.read_csv(PROCESSED / "hand_manifest.csv",
                           dtype={"split_group": str, "flags": str, "reasons": str})
    spec, options = load_config()
    try:
        summary = analyse(FEATURES, manifest, nz.feature_metadata(spec, options), OUTPUT)
    except fa.IncompleteExtractionError as error:
        print(f"REFUSED: {error}", file=sys.stderr)
        return 2
    # Manifest, model, settings and matching rules must be those used to extract.
    rules = json.loads((REPOSITORY / "configs/detection_benchmark.json").read_text())
    stored = json.loads((FEATURES / "metadata.json").read_text(encoding="utf-8"))["fingerprints"]
    same = stored == landmarks.run_fingerprints(
        PROCESSED / "hand_manifest.csv", spec, options, rules)
    reserved = set(json.loads((PROCESSED / "benchmark_groups.json").read_text()))
    metadata = pd.read_csv(FEATURES / "metadata.csv", usecols=["split_group", "in_benchmark_group"],
                           dtype={"split_group": str})
    flags_ok = bool((metadata["split_group"].isin(reserved) == metadata["in_benchmark_group"]).all())
    print(json.dumps({**summary, "fingerprints_equal_current_run": same,
                      "reserved_groups": len(reserved), "development_flags_correct": flags_ok},
                     indent=2))
    integrity, schema = summary["integrity"], summary["schema_and_leakage"]
    ok = (same and flags_ok and integrity["rows_aligned_with_metadata"]
          and integrity["labels_equal_manifest"]
          and integrity["nan_values"] == integrity["infinite_values"] == 0
          and schema["fingerprints_match_current_code"]
          and schema["feature_names_are_the_63_coordinates"]
          and all(summary["sources"].values()))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
