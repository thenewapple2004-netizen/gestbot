"""Run the descriptive analysis and save the results to artifacts/results/."""

from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import pandas as pd

from gesturecontrol.dataset import analysis as da

REPOSITORY = Path(__file__).resolve().parents[1]
DATASET = REPOSITORY / "data" / "raw" / "hagrid" / "hagrid-sample-30k-384p"
RESULTS = REPOSITORY / "artifacts" / "results"


def main() -> None:
    pd.set_option("display.width", 200, "display.max_columns", None, "display.max_rows", 100)
    report = [
        "# Dataset analysis (downloaded HaGRID sample only)",
        "",
        "All figures describe the images on disk, not the complete HaGRID dataset.",
    ]

    def section(title: str, value) -> None:
        text = f"\n## {title}\n\n```\n{value}\n```"
        print(text)
        report.append(text)

    images, hands, info = da.load_dataset(
        DATASET, progress=lambda name: print(f"reading {name}", flush=True)
    )
    if images.empty:
        raise SystemExit(f"No images found under {DATASET}")
    gestures = info["gestures"]
    matched = images[images["matched"]]
    target = hands[hands["label"] != da.NO_GESTURE]

    classes = da.class_distribution(images, hands, gestures)
    targets = classes.drop(index=da.NO_GESTURE, errors="ignore")
    hand_stats = da.size_statistics(targets["hand_instances"])
    folder_stats = da.size_statistics(targets["images_in_folder"])
    people = da.participant_summary(images, hands)
    per_class = da.participants_per_class(images)
    boxes = da.bounding_box_statistics(hands)
    checks = da.quality_checks(images, hands, info, gestures)
    hands_per_image = matched["n_labels"].value_counts().sort_index()
    single = int(hands_per_image.get(1, 0))
    multiple = int(hands_per_image[hands_per_image.index > 1].sum())
    small = {
        f"min_side_below_{t}px": {
            "hands": int((hands["min_side_px"] < t).sum()),
            "pct": float(100 * (hands["min_side_px"] < t).mean()),
        }
        for t in da.SMALL_SIDE_THRESHOLDS
    }

    summary = {
        "scope": "downloaded sample only",
        "downloaded_images": len(images),
        "matched_images": len(matched),
        "hand_instances": len(hands),
        "target_gesture_instances": int(target["label"].notna().sum()),
        "no_gesture_instances": int((hands["label"] == da.NO_GESTURE).sum()),
        "unique_participants": int(matched["participant"].nunique()),
        "target_classes": len(gestures),
        "annotation_files": info["annotation_files"],
        "annotation_records_in_files": info["annotation_records"],
        "single_hand_images": single,
        "multiple_hand_images": multiple,
        "single_hand_pct": 100 * single / len(matched),
        "multiple_hand_pct": 100 * multiple / len(matched),
        "class_sizes_hand_instances": hand_stats,
        "class_sizes_images": folder_stats,
        "images_per_participant": {
            name: float(getattr(people["images"], name)()) for name in ("min", "max", "mean", "median")
        },
        "participants_in_several_classes": int((people["gesture_classes"] > 1).sum()),
        "small_hands": small,
        "quality_checks": checks,
    }

    section("Summary", json.dumps(summary, indent=2))
    section("Class distribution", classes.round(2).to_string())
    section("value_counts() of hand labels", hands["label"].value_counts().to_string())
    section(
        "value_counts(normalize=True) of leading_hand (one value per image)",
        matched["leading_hand"].value_counts(normalize=True, dropna=False).round(4).to_string(),
    )
    section("value_counts() of leading_hand", matched["leading_hand"].value_counts(dropna=False).to_string())
    section("describe() of leading_conf", matched["leading_conf"].describe().round(4).to_string())
    section("value_counts() of leading_conf", matched["leading_conf"].value_counts().sort_index().to_string())
    section("value_counts() of hands per image", hands_per_image.to_string())
    section(
        "groupby().agg(): images per folder",
        matched.groupby("folder_gesture")
        .agg(images=("image_id", "size"), participants=("participant", "nunique"),
             mean_hands=("n_labels", "mean"))
        .round(3)
        .to_string(),
    )
    section("isnull().sum() on the image table", images.isnull().sum().to_string())
    section("isnull().sum() on the hand table", hands.isnull().sum().to_string())
    section("nunique() on the image table", images.nunique().to_string())
    section("duplicated().sum() on image_id", images["image_id"].duplicated().sum())
    section("describe() of images per participant", people["images"].describe().round(3).to_string())
    section("describe() of hand instances per participant", people["hand_instances"].describe().round(3).to_string())
    section("value_counts() of images per participant", people["images"].value_counts().sort_index().to_string())
    section("value_counts() of gesture classes per participant", people["gesture_classes"].value_counts().sort_index().to_string())
    section("Participants per class", per_class.round(2).to_string())

    overall = boxes[boxes["label"] == "ALL"].drop(columns="label").set_index("measure")
    section("describe() of all valid boxes", overall.round(4).to_string())
    by_label = hands[hands["box_valid"]].groupby("label")["min_side_px"]
    section(
        "groupby('label').agg() of the shorter box side in pixels",
        by_label.agg(["count", "min", "median", "mean", "max"]).sort_values("median").round(1).to_string(),
    )
    section(
        "quantile() of the shorter box side in pixels",
        hands["min_side_px"].quantile(da.PERCENTILES).round(1).to_string(),
    )
    area = hands.loc[hands["box_valid"], "area_norm"].to_numpy()
    section(
        "NumPy on normalized area (np.std uses ddof=0 unless told otherwise)",
        f"min={np.min(area):.6f} max={np.max(area):.6f} mean={np.mean(area):.6f} "
        f"median={np.median(area):.6f} std={np.std(area, ddof=1):.6f}",
    )
    smallest = hands.sort_values("min_side_px")[
        ["folder_gesture", "label", "width_px", "height_px"]
    ].head(10)
    section("sort_values(): ten smallest hands", smallest.round(1).to_string(index=False))
    sizes = images.groupby(["width", "height"]).size().sort_values(ascending=False)
    buffer = io.StringIO()
    print(f"distinct sizes: {len(sizes)}", sizes.head(10).to_string(), sep="\n", file=buffer)
    section("Image sizes (width, height), ten most common", buffer.getvalue().strip())
    shorter = images[["width", "height"]].min(axis=1)
    section("describe() of the shorter image side", shorter.describe().round(2).to_string())

    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "dataset_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    classes.to_csv(RESULTS / "class_distribution.csv")
    people.to_csv(RESULTS / "participant_summary.csv")
    boxes.to_csv(RESULTS / "bounding_box_statistics.csv", index=False)
    (RESULTS / "dataset_analysis.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print(f"\nSaved results to {RESULTS}")


if __name__ == "__main__":
    main()
