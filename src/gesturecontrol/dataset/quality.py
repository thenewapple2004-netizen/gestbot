"""Data quality checks and the cleaned hand manifest. Read-only on the dataset.

Every annotated hand gets one manifest row with a status:
  include  usable for feature extraction (it may still carry warning flags)
  review   held out until a person decides; the label or identity is doubtful
  exclude  invalid, cannot be used

Warning flags such as "small_hand" never change the status by themselves.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

NO_GESTURE = "no_gesture"
FOLDER_PREFIX = "train_val_"
REQUIRED_FIELDS = ("bboxes", "labels", "user_id")
# Allowed overshoot of a box beyond the image, as a fraction of the image size.
# 1e-5 is under 0.01 pixel for our largest image side (about 1000 px).
BOUNDARY_TOLERANCE = 1e-5
PARTICIPANT_PATTERN = re.compile(r"[0-9a-f]{64}")

# Candidate thresholds in pixels, used only to flag hands for later testing.
SIZE_THRESHOLDS = (20, 32, 48)
EXTREMELY_SMALL_PX = 20  # shorter side
NARROW_OR_SHORT_PX = 20
EDGE_MARGIN_PX = 1.0  # box this close to the border may cut off the hand
ELONGATED_ASPECT = 2.5  # width/height above this, or below its inverse
OVERLAP_IOU = 0.5
DARK_MEAN, BRIGHT_MEAN = 40, 220  # mean grey level of the whole image


# ---------------------------------------------------------------- annotations
def _is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def check_box(box) -> list[str]:
    """Problems with one [left, top, width, height] box given as image fractions."""
    if box is None:
        return ["missing_box"]
    if not isinstance(box, (list, tuple)) or len(box) != 4 or not all(map(_is_number, box)):
        return ["malformed_box"]
    x, y, w, h = box
    if w <= 0 or h <= 0:
        return ["non_positive_size"]
    low, high = -BOUNDARY_TOLERANCE, 1 + BOUNDARY_TOLERANCE
    if x < low or y < low or x + w > high or y + h > high:
        return ["box_outside_image"]
    return []


def crosses_edge_by_rounding(box) -> bool:
    x, y, w, h = box
    return not check_box(box) and (x < 0 or y < 0 or x + w > 1 or y + h > 1)


def check_record(record) -> list[str]:
    """Problems with a whole annotation record (not with single boxes)."""
    if record is None:
        return ["no_annotation"]
    if not isinstance(record, dict):
        return ["malformed_record"]
    problems = []
    for field in REQUIRED_FIELDS:
        if record.get(field) in (None, "", []):
            problems.append(f"missing_{field}")
    boxes, labels = record.get("bboxes"), record.get("labels")
    if any(value is not None and not isinstance(value, list) for value in (boxes, labels)):
        return problems + ["malformed_record"]
    if len(boxes or []) != len(labels or []):
        problems.append("box_label_count_mismatch")
    user = record.get("user_id")
    if user and not (isinstance(user, str) and PARTICIPANT_PATTERN.fullmatch(user)):
        problems.append("invalid_user_id")
    return problems


def iou(a, b) -> float:
    """Intersection over union of two [left, top, width, height] boxes."""
    width = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
    height = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
    if width <= 0 or height <= 0:
        return 0.0
    overlap = width * height
    return overlap / (a[2] * a[3] + b[2] * b[3] - overlap)


# --------------------------------------------------------------------- images
def inspect_image(path: Path) -> dict:
    """Read one file once: hash it, decode it and report problems."""
    result = {"sha256": None, "dhash": None, "width": None, "height": None,
              "channels": None, "brightness": None, "errors": [], "warnings": []}
    try:
        data = path.read_bytes()
    except OSError:
        result["errors"].append("unreadable_file")
        return result
    if not data:
        result["errors"].append("empty_file")
        return result
    result["sha256"] = hashlib.sha256(data).hexdigest()
    if not data.startswith(b"\xff\xd8"):
        result["warnings"].append("not_jpeg_content")
    elif not data.rstrip(b"\x00").endswith(b"\xff\xd9"):
        result["warnings"].append("jpeg_end_marker_missing")  # possibly truncated
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_ANYCOLOR)
    if image is None:
        result["errors"].append("decode_failed")
        return result
    height, width = image.shape[:2]
    channels = 1 if image.ndim == 2 else image.shape[2]
    if width <= 0 or height <= 0:
        result["errors"].append("invalid_dimensions")
        return result
    if channels != 3:
        result["warnings"].append("unexpected_channel_count")
    grey = image if channels == 1 else cv2.cvtColor(image[:, :, :3], cv2.COLOR_BGR2GRAY)
    small = cv2.resize(grey, (9, 8), interpolation=cv2.INTER_AREA)
    result.update(
        width=width,
        height=height,
        channels=channels,
        brightness=float(grey.mean()),
        # Difference hash: 64 bits describing the rough light/dark layout.
        dhash=np.packbits(small[:, 1:] > small[:, :-1]).tobytes().hex(),
    )
    return result


# ----------------------------------------------------------------- duplicates
def duplicate_groups(items: pd.DataFrame, key: str) -> list[list[int]]:
    """Index lists of rows that share the same non-null value of `key`."""
    known = items.dropna(subset=[key])
    return [list(g.index) for _, g in known.groupby(key, sort=False) if len(g) > 1]


def resolve_exact_duplicates(images: pd.DataFrame) -> dict[int, tuple[str, str]]:
    """Decide what to do with identical files.

    Same annotation: keep the first path, exclude the copies.
    Different annotation or participant: hold the whole group for review.
    """
    decisions = {}
    for group in duplicate_groups(images, "sha256"):
        group = sorted(group, key=lambda i: images.at[i, "image_path"])
        if images.loc[group, "annotation_key"].nunique(dropna=False) > 1:
            decisions.update({i: ("review", "conflicting_duplicate") for i in group})
        else:
            decisions.update({i: ("exclude", "exact_duplicate_copy") for i in group[1:]})
    return decisions


def split_groups(images: pd.DataFrame, links: list[list[str]] | None = None) -> dict[str, str]:
    """Map participant -> group.

    Participants are merged when they share an identical file, or when a
    reviewed link says that their images show the same person.

    A later train/test split by group therefore never separates exact copies.
    """
    parent = {user: user for user in images["participant_id"].dropna()}

    def find(user):
        while parent[user] != user:
            parent[user] = parent[parent[user]]
            user = parent[user]
        return user

    by_link = [list(images.index[images["image_id"].isin(ids)]) for ids in links or []]
    for group in duplicate_groups(images, "sha256") + by_link:
        users = images.loc[group, "participant_id"].dropna().tolist()
        for other in users[1:]:
            parent[find(other)] = find(users[0])
    roots = {user: find(user) for user in sorted(parent)}
    codes = {root: f"G{n:05d}" for n, root in enumerate(sorted(set(roots.values())), start=1)}
    return {user: codes[root] for user, root in roots.items()}


# ----------------------------------------------------------------- assessment
def hand_flags(box, width: int, height: int) -> list[str]:
    """Warnings about a valid box that may make detection difficult."""
    x, y, w, h = box
    width_px, height_px = w * width, h * height
    flags = []
    if min(width_px, height_px) < EXTREMELY_SMALL_PX:
        flags.append("extremely_small")
    elif min(width_px, height_px) < SIZE_THRESHOLDS[1]:
        flags.append("small_hand")
    if width_px < NARROW_OR_SHORT_PX:
        flags.append("narrow_box")
    if height_px < NARROW_OR_SHORT_PX:
        flags.append("short_box")
    if (x * width <= EDGE_MARGIN_PX or y * height <= EDGE_MARGIN_PX
            or (1 - x - w) * width <= EDGE_MARGIN_PX or (1 - y - h) * height <= EDGE_MARGIN_PX):
        flags.append("possibly_clipped")
    if not 1 / ELONGATED_ASPECT <= width_px / height_px <= ELONGATED_ASPECT:
        flags.append("elongated_box")
    return flags


def assess(
    root: Path,
    progress: Callable[[str], None] | None = None,
    links: list[list[str]] | None = None,
):
    """Check every downloaded image. Return (images, hands, extra counts)."""
    local_ids = {p.stem for p in (root / "hagrid_30k").glob("*/*.jpg")}
    records, recognised = {}, set()
    extra = Counter()

    def count_duplicate_keys(pairs):
        result = dict(pairs)
        extra["duplicate_keys_in_annotation_files"] += len(pairs) - len(result)
        return result

    for file in sorted((root / "ann_train_val").glob("*.json")):
        recognised.add(file.stem)
        data = json.loads(file.read_text(encoding="utf-8"), object_pairs_hook=count_duplicate_keys)
        records[file.stem] = {i: data[i] for i in local_ids & data.keys()}
    recognised.add(NO_GESTURE)

    rows = []
    for folder in sorted(p for p in (root / "hagrid_30k").iterdir() if p.is_dir()):
        gesture = folder.name.removeprefix(FOLDER_PREFIX)
        if progress:
            progress(gesture)
        for path in sorted(p for p in folder.iterdir() if p.is_file()):
            record = records.get(gesture, {}).get(path.stem)
            problems = check_record(record)
            entry = record if isinstance(record, dict) else {}
            user = entry.get("user_id")
            rows.append(
                {
                    "image_path": path.relative_to(root).as_posix(),
                    "image_id": path.stem,
                    "folder_gesture": gesture,
                    **inspect_image(path),
                    "record": entry,
                    "record_problems": problems,
                    "participant_id": user if user and "invalid_user_id" not in problems else None,
                    # Equal keys mean the same boxes, labels and participant.
                    "annotation_key": json.dumps(
                        [entry.get(f) for f in REQUIRED_FIELDS]) if entry else None,
                }
            )
    images = pd.DataFrame(rows)

    duplicates = resolve_exact_duplicates(images)
    groups = split_groups(images, links)
    extra["duplicate_image_ids"] = int(images["image_id"].duplicated().sum())
    extra["duplicate_annotation_record_groups"] = len(duplicate_groups(images, "annotation_key"))
    extra["exact_duplicate_file_groups"] = len(duplicate_groups(images, "sha256"))
    similar = [g for g in duplicate_groups(images, "dhash") if images.loc[g, "sha256"].nunique() > 1]
    extra["similar_image_groups"] = len(similar)
    extra["similar_groups_across_participants"] = sum(
        images.loc[g, "participant_id"].nunique() > 1 for g in similar
    )
    similar_indexes = {i for g in similar for i in g}

    hands, image_status, image_reasons = [], [], []
    for index, image in images.iterrows():
        record, gesture = image["record"], image["folder_gesture"]
        boxes = record.get("bboxes") if isinstance(record.get("bboxes"), list) else []
        labels = record.get("labels") if isinstance(record.get("labels"), list) else []

        # Problems that apply to the image and therefore to all of its hands.
        exclude = list(image["errors"]) + [p for p in image["record_problems"]
                                           if p not in ("missing_user_id", "invalid_user_id")]
        review = [p for p in image["record_problems"] if p in ("missing_user_id", "invalid_user_id")]
        if labels and gesture not in labels:
            review.append("folder_label_mismatch")
        if any(w != "not_jpeg_content" for w in image["warnings"]):
            review += image["warnings"]
        if index in duplicates:
            status, reason = duplicates[index]
            (review if status == "review" else exclude).append(reason)
        image_flags = [w for w in image["warnings"] if w not in review]
        if index in similar_indexes:
            image_flags.append("similar_to_other_image")
        if pd.notna(image["brightness"]):
            if image["brightness"] < DARK_MEAN:
                image_flags.append("dark_image")
            elif image["brightness"] > BRIGHT_MEAN:
                image_flags.append("bright_image")

        overall = "exclude" if exclude else "review" if review else "include"
        image_status.append(overall)
        image_reasons.append(";".join(exclude + review))

        for hand in range(max(len(boxes), len(labels))):
            box = boxes[hand] if hand < len(boxes) else None
            label = labels[hand] if hand < len(labels) else None
            invalid = check_box(box)
            if not isinstance(label, str) or not label:
                invalid.append("missing_label")
            elif label not in recognised:
                invalid.append("unknown_label")
            flags = list(image_flags)
            usable = not invalid and pd.notna(image["width"])
            if usable:
                width, height = int(image["width"]), int(image["height"])
                flags += hand_flags(box, width, height)
                if crosses_edge_by_rounding(box):
                    flags.append("boundary_rounding")
                if any(iou(box, other) > OVERLAP_IOU for n, other in enumerate(boxes)
                       if n != hand and not check_box(other)):
                    flags.append("overlapping_box")
            x, y, w, h = box if not check_box(box) else [None] * 4
            hands.append(
                {
                    "instance_id": f"{image['image_id']}_{hand}",
                    "image_path": image["image_path"],
                    "image_id": image["image_id"],
                    "folder_gesture": gesture,
                    "hand_index": hand,
                    "label": label,
                    "hand_role": "no_gesture" if label == NO_GESTURE else "target",
                    "bbox_x": x, "bbox_y": y, "bbox_w": w, "bbox_h": h,
                    "image_width": image["width"], "image_height": image["height"],
                    "width_px": w * image["width"] if usable else None,
                    "height_px": h * image["height"] if usable else None,
                    "participant_id": image["participant_id"],
                    "split_group": groups.get(image["participant_id"]),
                    "status": "exclude" if invalid else overall,
                    "reasons": ";".join(exclude + review + invalid),
                    "flags": ";".join(flags),
                }
            )
    images["status"], images["reasons"] = image_status, image_reasons
    return images, pd.DataFrame(hands), dict(extra)


LIMITATIONS = [
    "Participant-independent evaluation cannot be guaranteed: only identical files and "
    "reviewed look-alike images were linked, so unidentified overlaps may remain.",
    "Size, clipping, elongation, overlap and brightness limits are engineering choices "
    "of this project, not requirements of the dataset or of MediaPipe.",
    "Blur and the visual correctness of labels were not assessed.",
]


def thresholds() -> dict:
    return {
        "status": "engineering choices, not established dataset requirements",
        "boundary_tolerance_fraction": BOUNDARY_TOLERANCE,
        "extremely_small_shorter_side_below_px": EXTREMELY_SMALL_PX,
        "small_hand_shorter_side_below_px": SIZE_THRESHOLDS[1],
        "narrow_or_short_below_px": NARROW_OR_SHORT_PX,
        "possibly_clipped_within_px_of_edge": EDGE_MARGIN_PX,
        "elongated_aspect_above_or_below_inverse": ELONGATED_ASPECT,
        "overlap_iou_above": OVERLAP_IOU,
        "dark_mean_grey_below": DARK_MEAN,
        "bright_mean_grey_above": BRIGHT_MEAN,
    }


def _totals(images: pd.DataFrame, hands: pd.DataFrame) -> dict:
    return {
        "images": int(images["image_id"].nunique()),
        "hand_instances": len(hands),
        "target_instances": int((hands["hand_role"] == "target").sum()),
        "no_gesture_instances": int((hands["hand_role"] == NO_GESTURE).sum()),
        "participants": int(hands["participant_id"].nunique()),
        "split_groups": int(hands["split_group"].nunique()),
    }


def cleaning_summary(images: pd.DataFrame, hands: pd.DataFrame) -> dict:
    """Compare everything annotated with what has status "include"."""
    kept_images = images[images["status"] == "include"]
    kept = hands[hands["status"] == "include"]
    before, after = _totals(images, hands), _totals(kept_images, kept)

    classes = pd.DataFrame(
        {"before": hands["label"].value_counts(), "after": kept["label"].value_counts()}
    ).fillna(0).astype(int).sort_index()
    for column in ("before", "after"):
        classes[f"{column}_pct"] = (100 * classes[column] / classes[column].sum()).round(3)
    classes["retention_pct"] = (100 * classes["after"] / classes["before"]).round(3)

    # A hand with several flags is counted once here.
    flagged = hands["flags"].fillna("") != ""
    status = {s: int((hands["status"] == s).sum()) for s in ("include", "review", "exclude")}
    image_status = {s: int((images["status"] == s).sum()) for s in status}
    shared = hands.groupby("image_id")["split_group"].nunique(dropna=False)
    return {
        "before": before,
        "after": after,
        "retention_pct": {
            key: round(100 * after[key] / before[key], 4) for key in before if before[key]
        },
        "hand_status": status,
        "image_status": image_status,
        "included_hands_with_any_flag": int((flagged & (hands["status"] == "include")).sum()),
        "included_hands_without_flags": int((~flagged & (hands["status"] == "include")).sum()),
        "class_distribution": classes.to_dict(orient="index"),
        "reconciliation": {
            "hand_statuses_add_up": sum(status.values()) == len(hands),
            "image_statuses_add_up": sum(image_status.values()) == len(images),
            "roles_add_up": all(
                t["target_instances"] + t["no_gesture_instances"] == t["hand_instances"]
                for t in (before, after)
            ),
            "classes_add_up": int(classes["before"].sum()) == len(hands)
            and int(classes["after"].sum()) == len(kept),
            "one_split_group_per_image": bool((shared == 1).all()),
            "one_split_group_per_participant": bool(
                (hands.groupby("participant_id")["split_group"].nunique() == 1).all()
            ),
        },
    }


def summarise(images: pd.DataFrame, hands: pd.DataFrame, extra: dict) -> dict:
    def count_codes(column) -> dict:
        codes: Counter = Counter()
        for value in column:
            codes.update(value.split(";") if isinstance(value, str) else value)
        codes.pop("", None)
        return dict(sorted(codes.items()))

    valid = hands.dropna(subset=["width_px"])
    shorter = valid[["width_px", "height_px"]].min(axis=1)
    below = defaultdict(dict)
    for limit in SIZE_THRESHOLDS:
        below["shorter_side"][f"<{limit}px"] = int((shorter < limit).sum())
        below["width"][f"<{limit}px"] = int((valid["width_px"] < limit).sum())
        below["height"][f"<{limit}px"] = int((valid["height_px"] < limit).sum())
    return {
        "images_checked": len(images),
        "hand_instances": len(hands),
        "image_status": images["status"].value_counts().to_dict(),
        "hand_status": hands["status"].value_counts().to_dict(),
        "image_errors": count_codes(images["errors"]),
        "image_warnings": count_codes(images["warnings"]),
        "channel_counts": {str(int(k)): int(v) for k, v in images["channels"].value_counts().items()},
        "annotation_record_problems": count_codes(images["record_problems"]),
        "hand_reasons": count_codes(hands["reasons"]),
        "hand_flags": count_codes(hands["flags"]),
        "hands_below_threshold": dict(below),
        "cleaning_summary": cleaning_summary(images, hands),
        "thresholds": thresholds(),
        "limitations": LIMITATIONS,
        **extra,
    }
