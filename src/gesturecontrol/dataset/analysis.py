"""Descriptive statistics for the HaGRID sample. Read-only on the dataset.

Two tables are built: one row per downloaded image and one row per annotated
hand. Only annotation records whose image exists on disk are used.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd

NO_GESTURE = "no_gesture"
FOLDER_PREFIX = "train_val_"
LEADING_HANDS = ("left", "right")
PERCENTILES = [0.01, 0.05, 0.25, 0.50, 0.75, 0.95, 0.99]
# Working thresholds for the shorter side of a hand box in pixels. They are our
# own choice for reporting, not limits published by MediaPipe.
SMALL_SIDE_THRESHOLDS = (20, 32, 48)
EDGE_TOLERANCE = 1e-6

SizeReader = Callable[[Path], "tuple[int, int] | None"]  # returns (width, height)

IMAGE_COLUMNS = [
    "image_id", "folder_gesture", "matched", "readable", "width", "height",
    "participant", "leading_hand", "leading_conf", "n_boxes", "n_labels",
]
HAND_COLUMNS = [
    "image_id", "folder_gesture", "participant", "hand_index", "label",
    "bbox_x", "bbox_y", "bbox_w", "bbox_h", "image_width", "image_height",
]


def read_image_size(path: Path) -> tuple[int, int] | None:
    """Decode one image and return (width, height), or None if unreadable."""
    import cv2

    image = cv2.imread(str(path))
    if image is None:
        return None
    height, width = image.shape[:2]
    return width, height


def load_dataset(
    root: Path,
    size_reader: SizeReader = read_image_size,
    progress: Callable[[str], None] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Build the image table, the hand table and loading information."""
    images: list[dict] = []
    hands: list[dict] = []
    info = {"annotation_records": 0, "duplicate_annotation_keys": 0, "annotation_files": 0}
    id_files: dict[str, int] = {}  # in how many annotation files each local id occurs
    local_ids = {path.stem for path in (root / "hagrid_30k").glob("*/*.jpg")}

    def count_duplicates(pairs):
        result = dict(pairs)
        info["duplicate_annotation_keys"] += len(pairs) - len(result)
        return result

    records_by_gesture = {}
    for annotation_file in sorted((root / "ann_train_val").glob("*.json")):
        records = json.loads(
            annotation_file.read_text(encoding="utf-8"), object_pairs_hook=count_duplicates
        )
        info["annotation_files"] += 1
        info["annotation_records"] += len(records)
        wanted = local_ids & records.keys()
        for image_id in wanted:
            id_files[image_id] = id_files.get(image_id, 0) + 1
        # Keep only records for downloaded images, to save memory.
        records_by_gesture[annotation_file.stem] = {i: records[i] for i in wanted}

    for folder in sorted(p for p in (root / "hagrid_30k").iterdir() if p.is_dir()):
        gesture = folder.name.removeprefix(FOLDER_PREFIX)
        records = records_by_gesture.get(gesture, {})
        if progress:
            progress(gesture)
        for path in sorted(folder.glob("*.jpg")):
            size = size_reader(path)  # one image in memory at a time
            width, height = size if size else (np.nan, np.nan)
            record = records.get(path.stem)
            entry = record or {}
            boxes, labels = entry.get("bboxes") or [], entry.get("labels") or []
            participant = entry.get("user_id") or None
            images.append(
                {
                    "image_id": path.stem,
                    "folder_gesture": gesture,
                    "matched": record is not None,
                    "readable": size is not None,
                    "width": width,
                    "height": height,
                    "participant": participant,
                    "leading_hand": entry.get("leading_hand"),
                    "leading_conf": entry.get("leading_conf"),
                    "n_boxes": len(boxes),
                    "n_labels": len(labels),
                }
            )
            for index in range(max(len(boxes), len(labels))):
                box = boxes[index] if index < len(boxes) else []
                x, y, w, h = box if len(box) == 4 else [np.nan] * 4
                hands.append(
                    {
                        "image_id": path.stem,
                        "folder_gesture": gesture,
                        "participant": participant,
                        "hand_index": index,
                        "label": labels[index] if index < len(labels) else None,
                        "bbox_x": x,
                        "bbox_y": y,
                        "bbox_w": w,
                        "bbox_h": h,
                        "image_width": width,
                        "image_height": height,
                    }
                )

    info["gestures"] = sorted(records_by_gesture)
    info["ids_in_several_annotation_files"] = sum(count > 1 for count in id_files.values())
    return (
        pd.DataFrame(images, columns=IMAGE_COLUMNS),
        add_box_measures(pd.DataFrame(hands, columns=HAND_COLUMNS)),
        info,
    )


def add_box_measures(hands: pd.DataFrame) -> pd.DataFrame:
    """Add area, pixel sizes, aspect ratio and a validity flag to each box."""
    hands = hands.copy()
    x, y, w, h = (hands[c].astype(float) for c in ("bbox_x", "bbox_y", "bbox_w", "bbox_h"))
    hands["area_norm"] = w * h
    hands["width_px"] = w * hands["image_width"]
    hands["height_px"] = h * hands["image_height"]
    hands["min_side_px"] = hands[["width_px", "height_px"]].min(axis=1, skipna=False)
    hands["aspect_px"] = hands["width_px"] / hands["height_px"].where(hands["height_px"] > 0)
    # Comparisons with NaN are False, so missing boxes count as invalid.
    hands["box_valid"] = (
        (x >= 0) & (y >= 0) & (w > 0) & (h > 0)
        & (x + w <= 1 + EDGE_TOLERANCE) & (y + h <= 1 + EDGE_TOLERANCE)
    )
    return hands


def class_distribution(images: pd.DataFrame, hands: pd.DataFrame, gestures: list[str]) -> pd.DataFrame:
    """Images per folder and hand instances per label."""
    folder = images["folder_gesture"].value_counts()
    label = hands["label"].value_counts()
    names = sorted(set(gestures) | set(folder.index) | set(label.index) - {NO_GESTURE})
    names = [n for n in names if n != NO_GESTURE] + ([NO_GESTURE] if NO_GESTURE in label else [])
    table = pd.DataFrame(index=pd.Index(names, name="gesture"))
    table["images_in_folder"] = folder.reindex(names, fill_value=0)
    table["hand_instances"] = label.reindex(names, fill_value=0)
    target = table.index != NO_GESTURE
    table["pct_of_all_hands"] = 100 * table["hand_instances"] / table["hand_instances"].sum()
    table["pct_of_target_hands"] = np.where(
        target, 100 * table["hand_instances"] / table.loc[target, "hand_instances"].sum(), np.nan
    )
    return table


def size_statistics(counts: pd.Series) -> dict:
    """Summary of class sizes. std is the sample standard deviation (ddof=1)."""
    return {
        "classes": int(counts.size),
        "total": int(counts.sum()),
        "min": int(counts.min()),
        "min_class": str(counts.idxmin()),
        "max": int(counts.max()),
        "max_class": str(counts.idxmax()),
        "mean": float(counts.mean()),
        "median": float(counts.median()),
        "std": float(counts.std()),
        "imbalance_ratio": float(counts.max() / counts.min()) if counts.min() > 0 else None,
    }


def participant_summary(images: pd.DataFrame, hands: pd.DataFrame) -> pd.DataFrame:
    """One row per participant, with a running code instead of the real id."""
    known = images.dropna(subset=["participant"])
    table = known.groupby("participant").agg(
        images=("image_id", "size"), gesture_classes=("folder_gesture", "nunique")
    )
    table["hand_instances"] = hands.groupby("participant").size().reindex(table.index, fill_value=0)
    table = table.sort_values(["images", "hand_instances"], ascending=False, kind="stable")
    table.index = pd.Index([f"P{n:05d}" for n in range(1, len(table) + 1)], name="participant_code")
    return table


def participants_per_class(images: pd.DataFrame) -> pd.DataFrame:
    """How many people appear in each class, and the largest single share."""
    known = images.dropna(subset=["participant"])
    per_pair = known.groupby(["folder_gesture", "participant"]).size()
    grouped = per_pair.groupby(level="folder_gesture")
    return pd.DataFrame(
        {
            "participants": grouped.size(),
            "largest_participant_share_pct": 100 * grouped.max() / grouped.sum(),
        }
    )


def bounding_box_statistics(hands: pd.DataFrame) -> pd.DataFrame:
    """describe() of every box measure, for all valid boxes and for each label."""
    measures = ["bbox_w", "bbox_h", "area_norm", "width_px", "height_px", "min_side_px", "aspect_px"]
    valid = hands[hands["box_valid"]]
    groups = [("ALL", valid)] + list(valid.groupby("label"))
    rows = []
    for label, group in groups:
        summary = group[measures].describe(percentiles=PERCENTILES).T
        summary.insert(0, "label", label)
        rows.append(summary.rename_axis("measure").reset_index())
    return pd.concat(rows, ignore_index=True)


def quality_checks(images: pd.DataFrame, hands: pd.DataFrame, info: dict, gestures: list[str]) -> dict:
    """Counts of possible problems. Nothing is changed or removed."""
    matched = images[images["matched"]]
    expected = set(gestures) | {NO_GESTURE}
    target_hands = hands[hands["label"].notna() & (hands["label"] != NO_GESTURE)]
    folder_found = hands.loc[hands["label"] == hands["folder_gesture"], "image_id"]
    return {
        "unreadable_images": int((~images["readable"]).sum()),
        "images_without_annotation": int((~images["matched"]).sum()),
        "duplicate_image_ids": int(images["image_id"].duplicated().sum()),
        "duplicate_keys_inside_annotation_files": info["duplicate_annotation_keys"],
        "image_ids_in_several_annotation_files": info["ids_in_several_annotation_files"],
        "images_without_hands": int(((matched["n_boxes"] == 0) & (matched["n_labels"] == 0)).sum()),
        "box_label_count_mismatches": int((matched["n_boxes"] != matched["n_labels"]).sum()),
        "missing_labels": int(hands["label"].isna().sum()),
        "unexpected_labels": int((hands["label"].notna() & ~hands["label"].isin(expected)).sum()),
        "missing_participant_ids": int(matched["participant"].isna().sum()),
        "missing_leading_hand": int(matched["leading_hand"].isna().sum()),
        "unexpected_leading_hand": int(
            (matched["leading_hand"].notna() & ~matched["leading_hand"].isin(LEADING_HANDS)).sum()
        ),
        "missing_or_out_of_range_leading_conf": int(
            (~matched["leading_conf"].astype(float).between(0, 1)).sum()
        ),
        "images_missing_their_folder_gesture": int((~matched["image_id"].isin(folder_found)).sum()),
        "target_hands_differing_from_folder": int(
            (target_hands["label"] != target_hands["folder_gesture"]).sum()
        ),
        "invalid_boxes": int((~hands["box_valid"]).sum()),
    }
