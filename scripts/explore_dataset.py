"""Initial, read-only exploration of the extracted HaGRID sample."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import cv2
import pandas as pd

ROOT = Path(__file__).resolve().parents[1] / "data" / "raw" / "hagrid" / "hagrid-sample-30k-384p"
ANNOTATIONS = ROOT / "ann_train_val"
IMAGES = ROOT / "hagrid_30k"
PREFIX = "train_val_"


def main() -> None:
    fields: Counter = Counter()
    labels: Counter = Counter()
    hands_per_image: Counter = Counter()
    leading_hand: Counter = Counter()
    checks: Counter = Counter()
    participants: set[str] = set()
    seen_ids: set[str] = set()
    sample_rows: list[dict] = []
    sample_images: list[Path] = []

    # One annotation file at a time, so only about 10 MB of JSON is held at once.
    for annotation_file in sorted(ANNOTATIONS.glob("*.json")):
        gesture = annotation_file.stem
        records = json.loads(annotation_file.read_text(encoding="utf-8"))
        images = sorted((IMAGES / f"{PREFIX}{gesture}").glob("*.jpg"))
        checks["annotation records"] += len(records)
        checks["images"] += len(images)

        for position, image in enumerate(images):
            record = records.get(image.stem)  # file name without .jpg is the key
            if record is None:
                checks["images without annotation"] += 1
                continue
            checks["images matched"] += 1
            checks["image id seen in two folders"] += image.stem in seen_ids
            seen_ids.add(image.stem)
            fields.update(record.keys())
            labels.update(record["labels"])
            hands_per_image[len(record["labels"])] += 1
            leading_hand[record.get("leading_hand")] += 1
            participants.add(record["user_id"])
            checks["bbox and label counts differ"] += len(record["bboxes"]) != len(record["labels"])
            checks["folder gesture missing from labels"] += gesture not in record["labels"]
            checks["bbox value outside 0..1"] += any(
                not 0 <= value <= 1 for box in record["bboxes"] for value in box
            )

            if position == 0:
                sample_images.append(image)
                # One DataFrame row per annotated hand.
                for hand, (label, box) in enumerate(zip(record["labels"], record["bboxes"])):
                    sample_rows.append(
                        {
                            "image_id": image.stem,
                            "folder_gesture": gesture,
                            "hand_index": hand,
                            "label": label,
                            "bbox_x": box[0],
                            "bbox_y": box[1],
                            "bbox_w": box[2],
                            "bbox_h": box[3],
                            "leading_hand": record.get("leading_hand"),
                            "leading_conf": record.get("leading_conf"),
                            "user_id": record["user_id"][:8],  # shortened for display
                        }
                    )

    print("=== Checks over the local images")
    for name, value in checks.items():
        print(f"{name}: {value}")
    print("fields (records containing each):", dict(fields))
    print("hand labels:", dict(sorted(labels.items())))
    print("hands per image:", dict(sorted(hands_per_image.items())))
    print("leading_hand values:", dict(leading_hand))
    print("distinct participants:", len(participants))

    print("\n=== Image properties (first image of each class)")
    for path in sample_images:
        image = cv2.imread(str(path))  # returns None if the file cannot be decoded
        if image is None:
            print(path.parent.name, "UNREADABLE")
            continue
        print(
            f"{path.parent.name:28} shape={image.shape} dtype={image.dtype} "
            f"min={image.min()} max={image.max()}"
        )

    frame = pd.DataFrame(sample_rows)
    pd.set_option("display.width", 200, "display.max_columns", None)
    print("\n=== head()\n", frame.head(), sep="")
    print("\n=== shape\n", frame.shape, sep="")
    print("\n=== columns\n", list(frame.columns), sep="")
    print("\n=== info()")
    frame.info()
    print("\n=== dtypes\n", frame.dtypes, sep="")


if __name__ == "__main__":
    main()
