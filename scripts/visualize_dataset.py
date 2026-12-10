"""Create the dataset figures in artifacts/results/visualizations/."""

from __future__ import annotations

import json
from pathlib import Path

from gesturecontrol.dataset import visualization as viz

REPOSITORY = Path(__file__).resolve().parents[1]
DATASET = REPOSITORY / "data" / "raw" / "hagrid" / "hagrid-sample-30k-384p"
MANIFEST = REPOSITORY / "data" / "processed" / "hand_manifest.csv"
RESULTS = REPOSITORY / "artifacts" / "results"
OUTPUT = RESULTS / "visualizations"


def main() -> None:
    manifest = viz.load_manifest(MANIFEST)
    quality = json.loads((RESULTS / "quality_summary.json").read_text(encoding="utf-8"))
    data = viz.chart_data(manifest)
    checks = viz.reconcile(data, quality)
    print("Reconciliation:", checks)
    if not all(checks.values()):
        raise SystemExit("Chart numbers do not match the quality report. No figures created.")

    saved = viz.create_figures(manifest, data, DATASET, OUTPUT)
    (OUTPUT / "chart_statistics.json").write_text(
        json.dumps({"seed": viz.SEED, "reconciliation": checks, **data}, indent=2), encoding="utf-8"
    )
    print(json.dumps({k: v for k, v in data.items() if k != "images_per_participant_counts"}, indent=1))
    for path in saved:
        print(f"{path.stat().st_size / 1024:8.0f} KB  {path.relative_to(REPOSITORY)}")


if __name__ == "__main__":
    main()
