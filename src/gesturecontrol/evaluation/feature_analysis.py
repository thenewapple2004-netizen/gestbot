"""Descriptive analysis of a finished feature dataset. Reads, never changes it.

Nothing here selects, removes or rescales features.
"""

from __future__ import annotations

import json
import sqlite3
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from gesturecontrol.dataset.quality import NO_GESTURE
from gesturecontrol.evaluation.sampling import SIZE_BANDS, size_band
from gesturecontrol.features import normalization as nz

ARRAY_KEYS = {"features", "labels", "instance_id", "feature_names", "schema"}
OUTPUT_FILES = ("features.npz", "landmarks.npz", "metadata.csv", "ledger.csv", "failures.csv")
EXPECTED_CONSTANT = ("x0", "y0", "z0")  # the wrist is the origin
HIGH_CORRELATION = 0.95
NEAR_CONSTANT_STD = 0.01  # palm units; reported only, nothing is removed
# Chosen before looking at any value: x, y, z of four fingertips.
REPRESENTATIVE = tuple(f"{axis}{tip}" for tip in (4, 8, 12, 20) for axis in "xyz")


class IncompleteExtractionError(Exception):
    pass


def require_complete(folder: Path, included_hands: int) -> None:
    """Refuse partial, stale or still-being-written extraction output.

    full_check.json is written only after a full run has exported and verified
    everything, so it is looked at first and nothing else is opened without it.
    """
    check = folder / "full_check.json"
    if not check.is_file():
        raise IncompleteExtractionError(
            f"{check} is missing: the full extraction has not finished. "
            "(A pilot export in the same folder does not count.)")
    if (folder / "checkpoint.sqlite-journal").exists():
        raise IncompleteExtractionError("The checkpoint is being written to.")
    missing = [n for n in (*OUTPUT_FILES, "summary.json", "metadata.json")
               if not (folder / n).is_file()]
    if missing:
        raise IncompleteExtractionError(f"Missing output files: {missing}")
    result = json.loads(check.read_text(encoding="utf-8"))
    failed = [name for name, passed in result["checks"].items() if not passed]
    if failed:
        raise IncompleteExtractionError(f"Extraction checks failed: {failed}")
    summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    if summary["hands_not_yet_processed"] != 0 or summary["hands_recorded"] != included_hands:
        raise IncompleteExtractionError(
            f"Only {summary['hands_recorded']} of {included_hands} included hands are recorded.")
    changed = [n for n in OUTPUT_FILES
               if (folder / n).stat().st_size != summary["storage_bytes"].get(n)
               or (folder / n).stat().st_mtime > check.stat().st_mtime + 1]
    if changed:
        raise IncompleteExtractionError(f"Files changed since verification: {changed}")


def load(folder: Path) -> dict:
    with np.load(folder / "features.npz") as saved:
        data = {key: saved[key] for key in saved.files}
    data["ledger"] = pd.read_csv(folder / "ledger.csv", low_memory=False,
                                 dtype={"split_group": str, "flags": str})
    data["metadata"] = pd.read_csv(folder / "metadata.csv", low_memory=False,
                                   dtype={"split_group": str, "flags": str})
    data["info"] = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
    return data


# ----------------------------------------------------------------- integrity
def integrity(data: dict, manifest: pd.DataFrame) -> dict:
    """Shape, bad values, alignment and duplicates (analyses 1 to 4)."""
    X, ids, labels = data["features"], data["instance_id"], data["labels"]
    metadata = data["metadata"]
    truth = manifest.set_index("instance_id")["label"].reindex(ids).fillna("").to_numpy(str)
    _, first, copies = np.unique(X, axis=0, return_inverse=True, return_counts=True)
    repeated = pd.DataFrame({"vector": first.ravel(), "group": metadata["split_group"]})
    repeated = repeated[copies[repeated["vector"]] > 1]
    same_length = len(X) == len(labels) == len(ids) == len(metadata)
    return {
        "shape": list(X.shape), "dtype": str(X.dtype), "bytes_in_memory": int(X.nbytes),
        "nan_values": int(np.isnan(X).sum()), "infinite_values": int(np.isinf(X).sum()),
        "rows_aligned_with_metadata": bool(same_length and list(ids) == metadata["instance_id"].tolist()
                                           and list(labels) == metadata["label"].tolist()),
        "labels_equal_manifest": bool(same_length and (truth == labels).all()),
        "duplicate_instance_ids": int(len(ids) - len(set(ids))),
        "rows_with_identical_features": int(len(repeated)),
        # Identical rows in different groups could leak between train and test.
        "identical_vectors_across_split_groups": int(
            (repeated.groupby("vector")["group"].nunique() > 1).sum()),
    }


def separation(data: dict, current: dict) -> dict:
    """Schema and fingerprints, and that nothing but geometry is a feature (14, 15)."""
    stored = json.loads(str(data["schema"]))
    try:
        nz.check_compatible(stored, current)
        compatible = True
    except nz.SchemaMismatchError:
        compatible = False
    names = [str(n) for n in data["feature_names"]]
    extra = sorted(set(data) - ARRAY_KEYS - {"ledger", "metadata", "info"})
    return {
        "schema_version": stored["schema"]["version"],
        "fingerprints_match_current_code": compatible,
        "feature_names_are_the_63_coordinates": names == list(nz.FEATURE_NAMES),
        "columns": int(data["features"].shape[1]),
        "unexpected_arrays_in_feature_file": extra,
        "metadata_columns_used_as_features": sorted(set(names) & set(data["metadata"].columns)),
    }


# ---------------------------------------------------------------- statistics
def feature_statistics(X: np.ndarray) -> pd.DataFrame:
    """One row per feature (analyses 5 and 6)."""
    values = X.astype(np.float64)
    table = pd.DataFrame({
        "feature": nz.FEATURE_NAMES, "mean": values.mean(axis=0), "std": values.std(axis=0),
        "min": values.min(axis=0), "p01": np.percentile(values, 1, axis=0),
        "median": np.median(values, axis=0), "p99": np.percentile(values, 99, axis=0),
        "max": values.max(axis=0), "variance": values.var(axis=0)})
    table["constant"] = np.ptp(values, axis=0) == 0
    table["expected_constant"] = table["feature"].isin(EXPECTED_CONSTANT)
    return table


def correlation(X: np.ndarray) -> tuple[pd.DataFrame, list]:
    """Pearson correlation of the features that vary, and the very high pairs (7)."""
    varying = np.flatnonzero(np.ptp(X, axis=0) > 0)
    names = [nz.FEATURE_NAMES[i] for i in varying]
    matrix = np.atleast_2d(np.corrcoef(X[:, varying].astype(np.float64), rowvar=False))
    high = [(names[a], names[b], round(float(matrix[a, b]), 4))
            for a, b in zip(*np.triu_indices(len(names), 1))
            if abs(matrix[a, b]) >= HIGH_CORRELATION]
    return pd.DataFrame(matrix, index=names, columns=names), sorted(
        high, key=lambda pair: -abs(pair[2]))


# ------------------------------------------------------------ what was kept
def class_table(ledger: pd.DataFrame) -> pd.DataFrame:
    """Counts and failures per class, before and after extraction (8 to 10)."""
    table = ledger.groupby("label")["status"].agg(
        before="size", after=lambda s: int((s == "ok").sum()))
    table["failed"] = table["before"] - table["after"]
    table["failure_rate"] = table["failed"] / table["before"]
    for column in ("before", "after"):
        table[f"{column}_share"] = table[column] / table[column].sum()
    return table


def imbalance(table: pd.DataFrame) -> dict:
    targets = table.drop(index=NO_GESTURE, errors="ignore")
    out = {}
    for column in ("before", "after"):
        counts = targets[column]
        out[column] = {
            "largest_over_smallest_gesture": round(float(counts.max() / counts.min()), 3)
            if counts.min() else None,
            "no_gesture_over_mean_gesture": round(float(table[column].get(NO_GESTURE, 0)
                                                        / counts.mean()), 3)
            if counts.mean() else None,
        }
    return out


def retention(ledger: pd.DataFrame) -> dict:
    """Participants and split groups that still have at least one hand (11)."""
    ok = ledger[ledger["status"] == "ok"]
    out = {}
    for name, column in (("participants", "participant_id"), ("split_groups", "split_group")):
        before, after = ledger[column].nunique(), ok[column].nunique()
        out[name] = {"before": int(before), "after": int(after), "lost": int(before - after)}
    reserved = ledger["in_benchmark_group"]
    out["hands_in_benchmark_groups"] = {"recorded": int(reserved.sum()),
                                        "extracted": int((ok["in_benchmark_group"]).sum())}
    return out


def handedness(ledger: pd.DataFrame) -> pd.DataFrame:
    """Extracted hands by label and MediaPipe's left/right prediction (12)."""
    ok = ledger[ledger["status"] == "ok"]
    return pd.crosstab(ok["label"], ok["handedness"])


def flag_table(ledger: pd.DataFrame) -> pd.DataFrame:
    """How often each quality flag occurs among successes and failures (13)."""
    out = {}
    for name, part in (("ok", ledger[ledger["status"] == "ok"]),
                       ("failed", ledger[ledger["status"] != "ok"])):
        flags = Counter(f for value in part["flags"].fillna("") for f in (value.split(";") if value
                                                                         else ["unflagged"]))
        out[name] = pd.Series(flags, dtype=float)
        out[f"{name}_pct"] = 100 * out[name] / max(len(part), 1)
    return pd.DataFrame(out).fillna(0).sort_index()


def failure_reasons(ledger: pd.DataFrame) -> pd.DataFrame:
    failed = ledger[ledger["status"] != "ok"]
    return pd.crosstab(failed["label"], failed["reason"])


# ------------------------------------------------- checks against the sources
def source_checks(folder: Path, data: dict) -> dict:
    """Compare the exported files with the checkpoint and rebuild every row from
    the saved landmarks (no model is run)."""
    ledger, metadata, X = data["ledger"], data["metadata"], data["features"]
    database = sqlite3.connect(f"file:{(folder / 'checkpoint.sqlite').as_posix()}?mode=ro", uri=True)
    try:
        rows = dict(database.execute("SELECT instance_id, status FROM hands"))
        images = database.execute("SELECT COUNT(*) FROM images").fetchone()[0]
        meta = dict(database.execute("SELECT key, value FROM meta"))
    finally:
        database.close()
    with np.load(folder / "landmarks.npz") as saved:
        ids, raw = saved["instance_id"], saved["landmarks"]
    rebuilt = np.stack([nz.feature_vector(points, int(w), int(h)) for points, w, h in zip(
        raw, metadata["image_width"], metadata["image_height"])])
    return {
        "checkpoint_images": images,
        "checkpoint_hands": len(rows),
        "ledger_equals_checkpoint": rows == dict(zip(ledger["instance_id"], ledger["status"])),
        "stored_fingerprints_equal_checkpoint": data["info"]["fingerprints"] == meta,
        "landmark_rows_aligned": list(ids) == list(data["instance_id"]),
        "features_rebuilt_from_landmarks_identical": bool(np.array_equal(rebuilt, X)),
    }


def geometry_checks(X: np.ndarray) -> dict:
    """Properties every normalized row must have (all rows; fixed rules only)."""
    shaped = X.reshape(-1, 21, 3)
    palms = np.linalg.norm(shaped[:, list(nz.KNUCKLES)], axis=2).mean(axis=1)
    return {
        "wrist_values_not_zero": int((shaped[:, 0] != 0).sum()),
        "palm_size_min": round(float(palms.min()), 6),
        "palm_size_max": round(float(palms.max()), 6),
        "largest_absolute_value": round(float(np.abs(X).max()), 3),
    }


def source_duplicates(data: dict) -> dict:
    ledger = data["ledger"]
    return {
        "duplicate_instance_ids_in_ledger": int(ledger["instance_id"].duplicated().sum()),
        "duplicate_image_and_hand_index": int(ledger[["image_path", "hand_index"]].duplicated().sum()),
    }


# ------------------------------------------------------------------- failures
def describe_hands(ledger: pd.DataFrame, manifest: pd.DataFrame) -> pd.DataFrame:
    """Add size band and single/multiple hand image to the ledger."""
    per_image = manifest.groupby("image_path")["instance_id"].size()
    shorter = ledger[["width_px", "height_px"]].min(axis=1)
    return ledger.assign(
        size_band=pd.Categorical([size_band(v) for v in shorter], SIZE_BANDS, ordered=True),
        image_hands=np.where(ledger["image_path"].map(per_image) > 1, "multiple", "single"),
        ok=ledger["status"] == "ok")


def success_by(hands: pd.DataFrame, column: str) -> pd.DataFrame:
    table = hands.groupby(column, observed=True)["ok"].agg(total="size", extracted="sum")
    table["failed"] = table["total"] - table["extracted"]
    table["success_rate"] = table["extracted"] / table["total"]
    return table


def reasons_by(hands: pd.DataFrame, column: str) -> pd.DataFrame:
    failed = hands[~hands["ok"]]
    return pd.crosstab(failed[column], failed["reason"])


def handedness_scores(metadata: pd.DataFrame) -> dict:
    s = metadata["handedness_score"]
    return {"min": round(float(s.min()), 3), "p01": round(float(s.quantile(0.01)), 3),
            "p05": round(float(s.quantile(0.05)), 3), "median": round(float(s.median()), 3),
            "mean": round(float(s.mean()), 3), "max": round(float(s.max()), 3),
            "share_below_0_8": round(float((s < 0.8).mean()), 4)}
