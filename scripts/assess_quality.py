"""Run the quality assessment and write the cleaned hand manifest."""

from __future__ import annotations

import json
from pathlib import Path

from gesturecontrol.dataset import quality

REPOSITORY = Path(__file__).resolve().parents[1]
DATASET = REPOSITORY / "data" / "raw" / "hagrid" / "hagrid-sample-30k-384p"
MANIFEST = REPOSITORY / "data" / "processed" / "hand_manifest.csv"
RESULTS = REPOSITORY / "artifacts" / "results"
LINKS = REPOSITORY / "configs" / "same_person_links.json"


def main() -> None:
    if not LINKS.is_file():
        raise SystemExit(
            f"Missing {LINKS}. It is kept out of Git; restore your private copy "
            "so that linked participants stay in one split group."
        )
    links = json.loads(LINKS.read_text(encoding="utf-8"))["links"]
    images, hands, extra = quality.assess(
        DATASET, progress=lambda name: print(f"checking {name}", flush=True), links=links
    )
    unknown = {i for pair in links for i in pair} - set(images["image_id"])
    if unknown:
        raise SystemExit(f"{LINKS.name} refers to {len(unknown)} image id(s) not in the dataset.")
    summary = quality.summarise(images, hands, extra)

    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    hands.to_csv(MANIFEST, index=False)
    held_out = hands[hands["status"] != "include"]
    held_out[["image_path", "hand_index", "label", "status", "reasons"]].to_csv(
        RESULTS / "quality_exclusions.csv", index=False
    )
    # Images with a problem but no annotated hand would not appear above.
    bad_images = images[images["status"] != "include"]
    bad_images[["image_path", "status", "reasons"]].to_csv(
        RESULTS / "quality_image_issues.csv", index=False
    )
    (RESULTS / "quality_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    included = hands[hands["status"] == "include"]
    print(json.dumps(summary, indent=2))
    print("\n=== Included hands per label")
    print(included["label"].value_counts().to_string())
    print("\n=== Held out")
    print(held_out[["image_path", "label", "status", "reasons"]].head(30).to_string(index=False))
    print(f"\nIncluded participants: {included['participant_id'].nunique()}, "
          f"split groups: {included['split_group'].nunique()}")
    print(f"Manifest: {MANIFEST}")
    checks = summary["cleaning_summary"]["reconciliation"]
    if not all(checks.values()):
        raise SystemExit(f"Counts do not reconcile: {checks}")


if __name__ == "__main__":
    main()
