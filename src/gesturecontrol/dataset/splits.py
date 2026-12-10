"""Group-based, stratified train/validation/test split and guarded loading.

Whole split groups are assigned to one partition. Only partition membership and
references to rows of features.npz are stored; features are not copied.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from gesturecontrol.evaluation.feature_analysis import SIZE_BANDS, size_band
from gesturecontrol.features import normalization as nz

PARTITIONS = ("train", "validation", "test")
# The test file sits in its own folder so that nothing picks it up by accident.
FILES = {"train": "train.csv", "validation": "validation.csv", "test": "sealed_test/test.csv"}
COLUMNS = ["instance_id", "split_group", "image_id", "label", "status", "feature_row"]
ALGORITHM = "greedy-group-stratification-v1"


class SplitError(RuntimeError):
    """The inputs or stored partitions cannot be trusted."""


class TestSetProtectedError(SplitError):
    """The final test set was requested without saying so explicitly."""


def block_sealed_test() -> None:
    """From now on, opening any file under sealed_test fails in this process."""
    def hook(event, arguments):
        if event == "open" and "sealed_test" in str(arguments[0]):
            raise TestSetProtectedError("The sealed test set must not be opened")
    sys.addaudithook(hook)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(Path(path).read_bytes())


def build_table(manifest: pd.DataFrame, ledger: pd.DataFrame,
                feature_ids: np.ndarray, feature_labels: np.ndarray) -> pd.DataFrame:
    """One row per included annotated hand, with its row in features.npz if it has one."""
    hands = manifest[manifest["status"] == "include"].copy()
    status = ledger.set_index("instance_id")["status"]
    if not hands["instance_id"].is_unique or set(status.index) != set(hands["instance_id"]):
        raise SplitError("The extraction ledger does not cover exactly the included hands")
    hands["status"] = status.loc[hands["instance_id"]].to_numpy()
    rows = pd.Series(np.arange(len(feature_ids)), index=feature_ids.astype(str))
    if not rows.index.is_unique or set(rows.index) != set(
            hands.loc[hands["status"] == "ok", "instance_id"]):
        raise SplitError("Feature rows and successful hands in the ledger differ")
    hands["feature_row"] = rows.reindex(hands["instance_id"]).astype("Int64").to_numpy()
    ok = hands["status"] == "ok"
    if not (feature_labels[hands.loc[ok, "feature_row"].to_numpy(int)].astype(str)
            == hands.loc[ok, "label"].to_numpy(str)).all():
        raise SplitError("Feature labels differ from the manifest")
    return hands.reset_index(drop=True)


def size_bands(hands: pd.DataFrame) -> pd.Series:
    """Band of the shorter side of each annotated box."""
    return hands[["width_px", "height_px"]].min(axis=1).map(size_band)


def stratification_matrix(hands: pd.DataFrame) -> pd.DataFrame:
    """Per group: annotated hands and usable hands per label, and hand-size bands."""
    parts = [
        pd.crosstab(hands["split_group"], hands["label"]).add_prefix("annotated:"),
        pd.crosstab(hands.loc[hands["status"] == "ok", "split_group"],
                    hands.loc[hands["status"] == "ok", "label"]).add_prefix("usable:"),
        pd.crosstab(hands["split_group"], size_bands(hands))
        .reindex(columns=list(SIZE_BANDS), fill_value=0).add_prefix("size:"),
    ]
    groups = sorted(hands["split_group"].unique())
    return pd.concat([p.reindex(groups, fill_value=0) for p in parts], axis=1).fillna(0)


def assign_groups(hands: pd.DataFrame, reserved: set[str], ratios: dict,
                  seed: int) -> dict[str, str]:
    """Deterministic greedy stratification.

    Reserved groups go to training first. The rest are taken from the largest to
    the smallest (ties ordered by a hash of seed and group) and each goes to the
    partition whose relative distance from its targets it reduces most.
    """
    if abs(sum(ratios.values()) - 1) > 1e-9 or set(ratios) != set(PARTITIONS):
        raise SplitError("Ratios must name train, validation and test and add up to 1")
    matrix = stratification_matrix(hands)
    missing = reserved - set(matrix.index)
    if missing:
        raise SplitError(f"{len(missing)} reserved groups are not in the dataset")
    values = matrix.to_numpy(float)
    keep = values.sum(0) > 0
    values = values[:, keep]
    target = np.outer([ratios[p] for p in PARTITIONS], values.sum(0))
    current = np.zeros_like(target)
    size = hands.groupby("split_group").size()
    position = {group: i for i, group in enumerate(matrix.index)}
    assignment = {}
    for group in sorted(reserved):
        assignment[group] = "train"
        current[0] += values[position[group]]
    rest = sorted(set(matrix.index) - reserved,
                  key=lambda g: (-size[g], sha256_bytes(f"{seed}:{g}".encode())))
    for group in rest:
        row = values[position[group]]
        cost = ((2 * (current - target) * row + row ** 2) / target).sum(1)
        best = int(np.argmin(cost))
        assignment[group] = PARTITIONS[best]
        current[best] += row
    return assignment


def partition_tables(hands: pd.DataFrame, assignment: dict) -> dict[str, pd.DataFrame]:
    partition = hands["split_group"].map(assignment)
    if partition.isna().any():
        raise SplitError("Some hands have no partition")
    return {name: hands.loc[partition == name, COLUMNS].sort_values("instance_id")
            .reset_index(drop=True) for name in PARTITIONS}


def to_csv_bytes(table: pd.DataFrame) -> bytes:
    return table.to_csv(index=False, lineterminator="\n").encode("utf-8")


def verify(hands: pd.DataFrame, tables: dict, reserved: set[str]) -> dict:
    """Leakage and completeness checks. Counts must be 0 and flags True."""
    joined = pd.concat([t.assign(partition=name) for name, t in tables.items()])
    joined = joined.merge(hands[["instance_id", "participant_id"]], on="instance_id", how="left")
    shared = {key: int((joined.groupby(column)["partition"].nunique() > 1).sum())
              for key, column in (("groups_in_two_partitions", "split_group"),
                                  ("participants_in_two_partitions", "participant_id"),
                                  ("images_in_two_partitions", "image_id"),
                                  ("samples_in_two_partitions", "instance_id"))}
    usable = hands[hands["status"] == "ok"]
    assigned = joined[joined["status"] == "ok"]
    expected = usable.set_index("instance_id")
    aligned = expected.loc[assigned["instance_id"], ["label", "feature_row"]]
    return {
        **shared,
        "duplicate_assignments": int(joined["instance_id"].duplicated().sum()),
        "hands_without_partition": int((~hands["instance_id"].isin(joined["instance_id"])).sum()),
        "groups_without_partition": len(set(hands["split_group"]) - set(joined["split_group"])),
        "reserved_groups_outside_train": len(
            reserved & set(joined.loc[joined["partition"] != "train", "split_group"])),
        "every_valid_sample_assigned_once": bool(
            sorted(assigned["instance_id"]) == sorted(usable["instance_id"])),
        "labels_and_rows_aligned": bool(
            (aligned["label"].to_numpy(str) == assigned["label"].to_numpy(str)).all()
            and (aligned["feature_row"].to_numpy(int)
                 == assigned["feature_row"].to_numpy(int)).all()),
        "every_label_in_every_partition": all(
            set(t.loc[t["status"] == "ok", "label"]) == set(usable["label"])
            for t in tables.values()),
    }


def passed(checks: dict) -> bool:
    return all(v is True if isinstance(v, bool) else v == 0 for v in checks.values())


def freeze(folder: Path, tables: dict, record: dict) -> dict:
    """Write the partitions once. Later runs may only confirm them.

    Returns the stored record. Different inputs or assignments raise SplitError.
    """
    contents = {name: to_csv_bytes(table) for name, table in tables.items()}
    record = {**record, "partition_fingerprints": {n: sha256_bytes(b) for n, b in contents.items()}}
    stored_path = folder / "split.json"
    if stored_path.exists():
        stored = json.loads(stored_path.read_text(encoding="utf-8"))
        for key in ("inputs", "config", "algorithm", "features", "partition_fingerprints",
                    "reserved_groups"):
            if stored.get(key) != record[key]:
                raise SplitError(f"Frozen split differs in '{key}'; nothing was changed")
        for name in PARTITIONS:
            if sha256_file(folder / FILES[name]) != stored["partition_fingerprints"][name]:
                raise SplitError(f"The stored {name} partition file was altered")
        return stored
    for name, content in contents.items():
        path = folder / FILES[name]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    # Written last: its presence means the split is complete.
    stored_path.write_text(json.dumps(record, indent=2), encoding="utf-8")
    return record


def read_rows(archive: Path, name: str, rows: np.ndarray) -> np.ndarray:
    """The requested rows of one array in an .npz file, in the requested order.

    The member is streamed: bytes of other rows pass through the decompressor
    and are dropped, so no array ever holds them.
    """
    with zipfile.ZipFile(archive) as bundle, bundle.open(f"{name}.npy") as file:
        version = np.lib.format.read_magic(file)
        reader = (np.lib.format.read_array_header_1_0 if version == (1, 0)
                  else np.lib.format.read_array_header_2_0)
        shape, fortran, dtype = reader(file)
        if fortran or dtype.hasobject:
            raise SplitError(f"Unsupported layout of {name}")
        if len(rows) and (rows.min() < 0 or rows.max() >= shape[0]):
            raise SplitError("Invalid partition indices")
        start, width = file.tell(), math.prod(shape[1:]) * dtype.itemsize
        result = np.empty((len(rows), *shape[1:]), dtype)
        for position in np.argsort(rows, kind="stable"):
            file.seek(start + int(rows[position]) * width)
            result[position] = np.frombuffer(file.read(width), dtype).reshape(shape[1:])
    return result


def load_accounting(name: str, splits: Path) -> pd.DataFrame:
    """Every annotated hand of training or validation, failed extractions included."""
    if name not in ("train", "validation"):
        raise TestSetProtectedError(f"load_accounting does not give {name!r}")
    record = json.loads((splits / "split.json").read_text(encoding="utf-8"))
    return _partition_file(name, splits, record)


def read_csv_rows(path: Path, ids: set[str], columns: list[str]) -> pd.DataFrame:
    """Only the rows whose instance_id is wanted; other rows are not kept."""
    with Path(path).open(newline="", encoding="utf-8") as file:
        kept = [[row[c] for c in columns] for row in csv.DictReader(file)
                if row["instance_id"] in ids]
    return pd.DataFrame(kept, columns=columns)


def _partition_file(name: str, splits: Path, record: dict) -> pd.DataFrame:
    if sha256_file(splits / FILES[name]) != record["partition_fingerprints"][name]:
        raise SplitError(f"The {name} partition file was altered")
    return pd.read_csv(splits / FILES[name], dtype={"split_group": str, "image_id": str,
                                                    "instance_id": str})


def _load(name: str, splits: Path, features: Path, current: dict):
    record = json.loads((splits / "split.json").read_text(encoding="utf-8"))
    nz.check_compatible(record["features"], current)
    if sha256_file(features / "features.npz") != record["inputs"]["features.npz"]:
        raise SplitError("features.npz is not the file this split was made from")
    table = _partition_file(name, splits, record)
    table = table[table["status"] == "ok"].reset_index(drop=True)
    rows = table["feature_row"].to_numpy(int)
    if len(set(rows)) != len(rows):
        raise SplitError("Invalid partition indices")
    archive = features / "features.npz"
    if not (read_rows(archive, "instance_id", rows).astype(str)
            == table["instance_id"].to_numpy(str)).all() or not (
            read_rows(archive, "labels", rows).astype(str) == table["label"].to_numpy(str)).all():
        raise SplitError("Partition indices no longer match sample IDs and labels")
    X = read_rows(archive, "features", rows)
    y = table["label"].to_numpy(str)
    nz.validate_features(X)
    return X, y, table[["instance_id", "split_group", "image_id"]]


def load_partition(name: str, splits: Path, features: Path, current: dict):
    """(X, y, references) of the training or validation hands. Never the test set."""
    if name not in ("train", "validation"):
        raise TestSetProtectedError(
            f"load_partition does not give {name!r}; the test set needs load_final_test")
    return _load(name, splits, features, current)


def load_final_test(splits: Path, features: Path, current: dict, *,
                    confirm_final_evaluation: bool = False):
    """Only for the one final evaluation, after model and thresholds are fixed."""
    if confirm_final_evaluation is not True:
        raise TestSetProtectedError("Pass confirm_final_evaluation=True for the final evaluation")
    return _load("test", splits, features, current)
