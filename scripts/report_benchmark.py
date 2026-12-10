"""Failure analysis, charts, report and failure sheet from benchmark_detection.py.

Outputs are private: the failure sheet contains identifiable photographs.
"""

from __future__ import annotations

import json

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from gesturecontrol.vision.config import REPOSITORY
from gesturecontrol.vision.drawing import draw_hands
from gesturecontrol.vision.isolated_client import IsolatedImageLandmarker

DATASET = REPOSITORY / "data/raw/hagrid/hagrid-sample-30k-384p"
OUTPUT = REPOSITORY / "artifacts/results/detection_benchmark"
SHOWN = {"full": ("Full image", "#2a78d6"), "crop_pad25": ("Crop +25%", "#1baf7a"),
         "crop_pad50": ("Crop +50%", "#eda100")}
BANDS = ["<20", "20-<32", "32-<48", ">=48"]


def sensitivity(rows: pd.DataFrame) -> dict:
    """Success rate if the matching limits were different (assignment kept)."""
    out = {}
    for min_iou, min_inside in ((0.1, 0.5), (0.2, 0.5), (0.3, 0.5), (0.4, 0.5), (0.5, 0.5),
                                (0.3, 0.0), (0.3, 0.8)):
        ok = ((rows["iou"] >= min_iou) & (rows["containment"] >= min_inside)
              & ~rows["outcome"].isin(["other_hand_only", "error", "ambiguous"]))
        out[f"iou>={min_iou}, inside>={min_inside}"] = {
            m: round(float(v), 4) for m, v in ok.groupby(rows["method"]).mean().items()
            if m in SHOWN}
    return out


def failures(rows: pd.DataFrame) -> dict:
    wide = rows.pivot(index="instance_id", columns="method", values="matched")
    meta = rows[rows["method"] == "full"].set_index("instance_id")
    missed = meta[~meta["matched"]]
    fallback = wide["full"] | wide["crop_pad50"]
    traits = {"hands under 32 px": meta["width_px"].combine(meta["height_px"], min) < 32,
              "image with several hands": meta["image_hands"] == "multiple",
              "no_gesture": meta["hand_role"] == "no_gesture",
              "inverted gesture": meta["label"].str.endswith("_inverted"),
              "brightness below 70": meta["brightness"] < 70,
              "possibly clipped": meta["flags"].str.contains("possibly_clipped")}
    return {
        "full_misses": len(missed),
        "full_miss_outcomes": missed["outcome"].value_counts().to_dict(),
        "full_miss_rate_with_and_without_trait": {
            name: {"with": round(float(1 - meta.loc[has, "matched"].mean()), 4),
                   "hands_with": int(has.sum()),
                   "without": round(float(1 - meta.loc[~has, "matched"].mean()), 4)}
            for name, has in traits.items() if has.any() and (~has).any()},
        "recovered_by_crop_pad50": int(wide.loc[missed.index, "crop_pad50"].sum()),
        "full_then_crop_pad50_by_band": {
            band: round(float(fallback[meta.index[meta["size_band"] == band]].mean()), 4)
            for band in BANDS},
        "missed_by_every_method": int((~wide.any(axis=1)).sum()),
    }


def bar_chart(path, categories, series, title, label, horizontal=False):
    """series: [(name, colour, values)]"""
    size = (8, 0.42 * len(categories) + 1.5) if horizontal else (8, 4.5)
    figure, axes = plt.subplots(figsize=size, dpi=140)
    positions, width = np.arange(len(categories)), 0.8 / len(series)
    for i, (name, colour, values) in enumerate(series):
        at = positions - 0.4 + width * (i + 0.5)
        draw = axes.barh if horizontal else axes.bar
        bars = draw(at, values, width * 0.92, color=colour, label=name)
        if len(series) == 1:
            axes.bar_label(bars, fmt="%.1f", padding=2, fontsize=8)
    if horizontal:
        axes.set_yticks(positions, categories)
        axes.invert_yaxis()
        axes.set_xlabel(label)
    else:
        axes.set_xticks(positions, categories, fontsize=8)
        axes.set_ylabel(label)
    axes.set_title(title, fontsize=11, loc="left")
    axes.spines[["top", "right"]].set_visible(False)
    axes.grid(axis="x" if horizontal else "y", alpha=0.25)
    axes.set_axisbelow(True)
    if len(series) > 1:
        axes.legend(frameon=False, fontsize=8, ncols=len(series), loc="upper center",
                    bbox_to_anchor=(0.5, -0.12 if not horizontal else -0.05))
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)


def charts(summary):
    methods = summary["methods"]
    names = [m.replace("_square", "\n+square") for m in methods]
    bar_chart(OUTPUT / "success_by_method.png", names,
              [("rate", "#2a78d6", [100 * v["success_rate"] for v in methods.values()])],
              "Matched-hand detection success, benchmark sample", "% of annotated hands")
    bar_chart(OUTPUT / "runtime_by_method.png", names,
              [("ms", "#2a78d6", [v["inference"]["median_ms"] for v in methods.values()])],
              "Median inference time per detector call", "milliseconds")
    for key, filename, title, categories, horizontal in (
            ("by_size_band", "success_by_size.png", "Success by shorter box side (px)", BANDS, False),
            ("by_label", "success_by_class.png", "Success by class",
             sorted(summary["by_label"]), True)):
        series = [(name, colour, [100 * summary[key][c][m]["rate"] for c in categories])
                  for m, (name, colour) in SHOWN.items()]
        bar_chart(OUTPUT / filename, categories, series, title, "% matched", horizontal)


def failure_sheet(rows: pd.DataFrame, count: int = 24) -> None:
    """A few missed hands per outcome, for the owner to inspect on this computer."""
    missed = rows[(rows["method"] == "full") & ~rows["matched"]]
    picked = (missed.sample(frac=1, random_state=1).groupby("outcome").head(count // 3)
              .head(count).sort_values(["outcome", "size_band"]))
    manifest = pd.read_csv(REPOSITORY / "data/processed/hand_manifest.csv",
                           usecols=["instance_id", "bbox_x", "bbox_y", "bbox_w", "bbox_h"])
    tiles = []
    with IsolatedImageLandmarker() as detector:
        for row in picked.merge(manifest, on="instance_id").itertuples():
            image = cv2.imread(str(DATASET / row.image_path))
            height, width = image.shape[:2]
            draw_hands(image, detector.detect(image), mirror=False)
            cv2.rectangle(image, (round(row.bbox_x * width), round(row.bbox_y * height)),
                          (round((row.bbox_x + row.bbox_w) * width),
                           round((row.bbox_y + row.bbox_h) * height)), (0, 0, 255), 2)
            scale = 360 / max(height, width)
            small = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            tile = np.full((390, 360, 3), 255, np.uint8)
            tile[30:30 + small.shape[0], :small.shape[1]] = small
            cv2.putText(tile, f"{row.label} {row.size_band} {row.outcome}", (4, 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
            tiles.append(tile)
    while len(tiles) % 6:
        tiles.append(np.full((390, 360, 3), 255, np.uint8))
    sheet = np.vstack([np.hstack(tiles[i:i + 6]) for i in range(0, len(tiles), 6)])
    cv2.imwrite(str(OUTPUT / "failure_examples_PRIVATE.jpg"), sheet)


def table(header, lines) -> str:
    rows = [header, ["---"] * len(header)] + lines
    return "\n".join("| " + " | ".join(map(str, r)) + " |" for r in rows)


def report(summary) -> str:
    def pct(value):
        return f"{100 * value:.1f}%"

    methods = summary["methods"]
    parts = ["# Hand detection benchmark (private; sample results, not the full dataset)",
             f"Date {summary['date']}, total run {summary['duration_s']} s. Crop methods use "
             "dataset annotations and are not available to a live webcam.",
             "## Sample", "```json\n" + json.dumps(summary["sample"], indent=1) + "\n```",
             "## Methods", table(
                 ["method", "matched/evaluated", "success", "95% interval", "reweighted",
                  "unmatched det.", "ambiguous", "mean/median/p95 ms", "total s"],
                 [[m, f"{v['matched']}/{v['hands_evaluated']}", pct(v["success_rate"]),
                   " to ".join(pct(x) for x in v["success_rate_95ci"]),
                   pct(v["success_rate_reweighted"]), v["unmatched_detections"],
                   v["ambiguous_detections"],
                   "/".join(str(round(v["inference"][k], 1))
                            for k in ("mean_ms", "median_ms", "p95_ms")),
                   v["total_processing_s"]] for m, v in methods.items()])]
    for key, title in (("by_label", "Class"), ("by_size_band", "Hand size"),
                       ("by_flag", "Quality flag"), ("by_role", "Target against no_gesture"),
                       ("by_image_hands", "Hands in image")):
        parts += [f"## {title}", table(
            ["group", "hands"] + list(methods),
            [[g, v["full"]["total"]] + [pct(v[m]["rate"]) for m in methods]
             for g, v in summary[key].items()])]
    for key in ("paired_with_full", "landmark_shift", "failure_analysis", "matching_sensitivity"):
        parts += [f"## {key}", "```json\n" + json.dumps(summary[key], indent=1) + "\n```"]
    return "\n\n".join(parts) + "\n"


def main() -> None:
    summary = json.loads((OUTPUT / "summary.json").read_text(encoding="utf-8"))
    rows = pd.read_csv(OUTPUT / "hand_results.csv", dtype={"flags": str, "split_group": str})
    rows["flags"] = rows["flags"].fillna("")
    summary["failure_analysis"] = failures(rows)
    summary["matching_sensitivity"] = sensitivity(rows)
    (OUTPUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    charts(summary)
    failure_sheet(rows)
    (OUTPUT / "report.md").write_text(report(summary), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("failure_analysis", "matching_sensitivity")}))


if __name__ == "__main__":
    main()
