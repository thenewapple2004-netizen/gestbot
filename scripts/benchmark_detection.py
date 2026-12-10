"""Compare full-image and annotation-assisted crop detection on a sample.

All outputs are private (artifacts/results/, data/processed/) and ignored by Git.
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import date

import cv2
import numpy as np
import pandas as pd

from gesturecontrol.evaluation import benchmark, sampling
from gesturecontrol.vision.config import REPOSITORY
from gesturecontrol.vision.isolated_client import IsolatedImageLandmarker

DATASET = REPOSITORY / "data/raw/hagrid/hagrid-sample-30k-384p"
MANIFEST = REPOSITORY / "data/processed/hand_manifest.csv"
OUTPUT = REPOSITORY / "artifacts/results/detection_benchmark"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, help="only the first N images (quick check)")
    args = parser.parse_args()
    # A partial run must not overwrite the full results that later steps use.
    output = OUTPUT / "quick_check" if args.limit else OUTPUT
    settings = json.loads((REPOSITORY / "configs/detection_benchmark.json").read_text())

    manifest = pd.read_csv(MANIFEST, dtype={"split_group": str, "flags": str, "reasons": str})
    population = sampling.eligible_hands(manifest)
    pool = sampling.development_pool(population, settings["pool_group_fraction"], settings["seed"])
    sample = sampling.stratified_sample(
        population, settings["seed_hands"], settings["min_per_size_band"], pool, settings["seed"])
    images = list(sample.groupby("image_id", sort=True))[: args.limit]
    print(f"{len(sample)} hands in {sample['image_id'].nunique()} images", flush=True)

    hand_rows, call_rows, found, brightness, unreadable = [], [], {}, {}, 0
    started = time.perf_counter()
    with IsolatedImageLandmarker() as detector:
        for _ in range(settings["warmup_calls"]):
            detector.detect(np.zeros((384, 512, 3), np.uint8))
        for number, (image_id, hands) in enumerate(images, 1):
            image = cv2.imread(str(DATASET / hands["image_path"].iat[0]))
            expected = (hands["image_height"].iat[0], hands["image_width"].iat[0])
            if image is None or image.shape[:2] != expected:
                unreadable += 1
                for method in benchmark.method_names(settings["crop_paddings"]):
                    for instance in hands["instance_id"]:
                        hand_rows.append({"instance_id": instance, "method": method,
                                          "outcome": "error", "matched": False,
                                          "iou": 0.0, "containment": 0.0})
                continue
            brightness[image_id] = float(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).mean())
            rows, calls, points = benchmark.benchmark_image(detector, image, hands, settings)
            hand_rows += rows
            call_rows += calls
            found.update(points)
            if number % 100 == 0:
                print(f"{number}/{len(images)} images", flush=True)
    duration = time.perf_counter() - started

    evaluated = sample[sample["instance_id"].isin({r["instance_id"] for r in hand_rows})]
    meta = evaluated[["instance_id", "image_id", "image_path", "label", "hand_role", "size_band",
                      "flags", "hands_in_image", "split_group", "width_px", "height_px"]].copy()
    meta["flags"] = meta["flags"].fillna("")
    meta["image_hands"] = np.where(meta["hands_in_image"] > 1, "multiple", "single")
    meta["brightness"] = meta["image_id"].map(brightness)
    rows = pd.DataFrame(hand_rows).merge(meta, on="instance_id", validate="many_to_one")
    calls = pd.DataFrame(call_rows)

    flag_rows = rows.assign(flag=rows["flags"].str.split(";")).explode("flag")
    flag_rows["flag"] = flag_rows["flag"].replace("", "unflagged")
    full = rows[rows["method"] == "full"]
    summary = {
        "date": date.today().isoformat(),
        "settings": settings,
        "duration_s": round(duration, 1),
        "unreadable_or_size_mismatch_images": unreadable,
        "sample": {
            "hands": len(meta), "seed_hands": int(evaluated["is_seed"].sum()),
            "images": int(meta["image_id"].nunique()),
            "split_groups": int(meta["split_group"].nunique()),
            "pool_split_groups": len(pool),
            "all_split_groups": int(population["split_group"].nunique()),
            "hands_in_used_groups": int(population["split_group"].isin(set(meta["split_group"])).sum()),
            "by_label": meta["label"].value_counts().sort_index().to_dict(),
            "by_size_band": meta["size_band"].value_counts().to_dict(),
            "by_image_hands": meta["image_hands"].value_counts().to_dict(),
            "flagged": int((meta["flags"] != "").sum()),
        },
        "methods": benchmark.summarise_methods(rows, calls, population, settings),
        "by_label": benchmark.rates(rows, "label"),
        "by_size_band": benchmark.rates(rows, "size_band"),
        "by_flag": benchmark.rates(flag_rows, "flag"),
        "by_role": benchmark.rates(rows, "hand_role"),
        "by_image_hands": benchmark.rates(rows, "image_hands"),
        "paired_with_full": {m: benchmark.paired(rows, "full", m)
                             for m in rows["method"].unique() if m != "full"},
        "landmark_shift": {
            f"{a} vs {b}": benchmark.landmark_shift(found, meta, a, b)
            for a, b in (("full", "full_square"), ("crop_pad25", "crop_pad25_square"),
                         ("crop_pad50", "crop_pad50_square"), ("full", "crop_pad50"))},
        # Is the matching rule driving the result? Recount with other IoU limits.
        "iou_of_matched_full": {
            "percentiles_1_5_50": [round(float(v), 3) for v in
                                   np.percentile(full.loc[full["matched"], "iou"], [1, 5, 50])],
        },
    }

    output.mkdir(parents=True, exist_ok=True)
    rows.to_csv(output / "hand_results.csv", index=False)
    calls.to_csv(output / "call_results.csv", index=False)
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if not args.limit:
        # The future test split must not use these groups.
        (REPOSITORY / "data/processed/benchmark_groups.json").write_text(
            json.dumps(sorted(set(meta["split_group"]))), encoding="utf-8")
    print(f"Done in {duration:.0f} s")
    for method, values in summary["methods"].items():
        print(f"{method:20s} {values['matched']}/{values['hands_evaluated']} "
              f"{values['success_rate']:.3f} median {values['inference']['median_ms']} ms")


if __name__ == "__main__":
    main()
