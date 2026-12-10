"""Extract normalized hand features from the cleaned manifest (resumable).

    python scripts/extract_landmarks.py --pilot 300   # check on benchmarked images
    python scripts/extract_landmarks.py               # everything; safe to re-run

MediaPipe runs only in the no-network sandbox. All outputs are private and stay
under data/processed/landmarks/. Ctrl+C is safe: run the same command again.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import sys

import numpy as np
import pandas as pd

from gesturecontrol.dataset import landmarks
from gesturecontrol.features import normalization as nz
from gesturecontrol.vision.config import REPOSITORY, load_config
from gesturecontrol.vision.isolated_client import IsolatedImageLandmarker
from gesturecontrol.vision.isolation import IsolationError

DATASET = REPOSITORY / "data/raw/hagrid/hagrid-sample-30k-384p"
PROCESSED = REPOSITORY / "data/processed"
MANIFEST = PROCESSED / "hand_manifest.csv"
OUTPUT = PROCESSED / "landmarks"
BENCHMARK = REPOSITORY / "artifacts/results/detection_benchmark/hand_results.csv"
EXPECTED = {"images": 31832, "hands": 38883, "target": 31832, "no_gesture": 7051,
            "gestures": 18, "split_groups": 7969}
PILOT_SEED = 20261211


def counts(manifest: pd.DataFrame) -> dict:
    kept = manifest[manifest["status"] == "include"]
    target = kept[kept["hand_role"] == "target"]
    return {"images": kept["image_id"].nunique(), "hands": len(kept), "target": len(target),
            "no_gesture": int((kept["hand_role"] == "no_gesture").sum()),
            "gestures": target["label"].nunique(), "split_groups": kept["split_group"].nunique()}


def pilot_images(manifest: pd.DataFrame, count: int) -> list[str]:
    """A fixed random choice among the images already used by the benchmark."""
    done = pd.read_csv(BENCHMARK, usecols=["image_id"])["image_id"].unique()
    rng = np.random.default_rng(PILOT_SEED)
    return sorted(rng.choice(np.sort(done), size=min(count, len(done)), replace=False).tolist())


def compare_with_earlier(folder, ids: set[str]) -> dict:
    """The pilot must reproduce the benchmark outcomes and the Task 5 features."""
    ledger = pd.read_csv(folder / "ledger.csv", low_memory=False).set_index("instance_id")
    bench = pd.read_csv(BENCHMARK, low_memory=False)
    bench = bench[(bench["method"] == "full") & bench["instance_id"].isin(ledger.index)]
    same = (ledger.loc[bench["instance_id"], "status"] == "ok").to_numpy() == bench["matched"].to_numpy()
    with np.load(folder / "features.npz") as new, np.load(PROCESSED / "pilot_features.npz") as old:
        row = {instance: n for n, instance in enumerate(new["instance_id"])}
        shared = [(row[i], n) for n, i in enumerate(old["instance_id"]) if i in row]
        largest = max((float(np.abs(new["features"][a] - old["features"][b]).max())
                       for a, b in shared), default=None)
        nz.check_compatible(json.loads(str(old["schema"])), json.loads(str(new["schema"])))
    return {"benchmark_hands_compared": int(len(bench)), "benchmark_same_outcome": int(same.sum()),
            "task5_features_compared": len(shared), "task5_largest_difference": largest}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pilot", type=int, help="only this many benchmarked images")
    args = parser.parse_args()
    if sys.platform == "win32":  # keep the laptop awake while this process runs
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)

    manifest = pd.read_csv(MANIFEST, dtype={"split_group": str, "flags": str, "reasons": str})
    actual = counts(manifest)
    if actual != EXPECTED:
        print(f"ERROR: manifest counts differ: {actual} != {EXPECTED}", file=sys.stderr)
        return 1
    reserved = set(json.loads((PROCESSED / "benchmark_groups.json").read_text()))
    spec, options = load_config()
    rules = json.loads((REPOSITORY / "configs/detection_benchmark.json").read_text())
    fingerprints = landmarks.run_fingerprints(MANIFEST, spec, options, rules)
    chosen = pilot_images(manifest, args.pilot) if args.pilot else None

    try:
        database = landmarks.open_checkpoint(OUTPUT / "checkpoint.sqlite", fingerprints)
        try:
            run = landmarks.extract(
                database, DATASET, manifest, rules, IsolatedImageLandmarker, chosen,
                progress_every=50 if args.pilot else 500,
                report=lambda text: print(text, flush=True))
        except KeyboardInterrupt:
            print("Interrupted. Finished images are saved; run the same command to resume.")
            return 130
        info = {"features": nz.feature_metadata(spec, options), "fingerprints": fingerprints,
                "last_run": run}
        done = landmarks.done_images(database)
        summary = landmarks.export(database, OUTPUT, manifest, reserved, info)
        database.close()
    except (landmarks.CheckpointMismatchError, landmarks.ExtractionStopped,
            IsolationError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1

    checks = landmarks.verify(OUTPUT, manifest, done)
    result = {"run": run, "checks": checks}
    if args.pilot:
        result["against_earlier_results"] = compare_with_earlier(OUTPUT, done)
    (OUTPUT / ("pilot_check.json" if args.pilot else "full_check.json")).write_text(
        json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result))
    print(json.dumps({k: v for k, v in summary.items() if k != "by_label"}))
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
