import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from gesturecontrol.dataset import splits
from gesturecontrol.features import normalization as nz

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "make_splits.py"
CURRENT = {"schema_fingerprint": "s", "extraction_fingerprint": "e"}
CONFIG = {"seed": 42, "ratios": {"train": 0.7, "validation": 0.15, "test": 0.15},
          "reserved_partition": "train"}
RESERVED = {"G000", "G001", "G002"}
LABELS = ["fist", "palm", "no_gesture"]


def script():
    spec = importlib.util.spec_from_file_location("make_splits", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def dataset(folder: Path) -> Path:
    """60 groups, each with one participant, two images and six hands."""
    rows = []
    for g in range(60):
        for h in range(6):
            rows.append({
                "instance_id": f"i{g:02d}{h}", "image_id": f"m{g:02d}{h // 3}",
                "participant_id": f"p{g}", "split_group": f"G{g:03d}", "label": LABELS[h % 3],
                "status": "include", "flags": "", "width_px": 40.0 + g % 20, "height_px": 60.0})
    manifest = pd.DataFrame(rows)
    features = folder / "landmarks"
    features.mkdir(parents=True)
    manifest.to_csv(folder / "hand_manifest.csv", index=False)
    (folder / "benchmark_groups.json").write_text(json.dumps(sorted(RESERVED)))
    ok = manifest.index % 7 != 0
    ledger = manifest[["instance_id"]].assign(status=np.where(ok, "ok", "not_detected"))
    ledger.to_csv(features / "ledger.csv", index=False)
    kept = manifest[ok]
    # Each row carries its own number, so misalignment would be visible.
    X = np.repeat(np.arange(len(kept), dtype=np.float32)[:, None], 63, axis=1)
    np.savez(features / "features.npz", features=X, labels=kept["label"].to_numpy(str),
             instance_id=kept["instance_id"].to_numpy(str))
    (features / "metadata.json").write_text(json.dumps({
        "features": CURRENT,
        "fingerprints": {"manifest_sha256": splits.sha256_file(folder / "hand_manifest.csv")}}))
    return features


def run(folder: Path, out: str = "splits", **config):
    return script().run(folder, folder / "landmarks", folder / out, folder / f"{out}_report",
                        {**CONFIG, **config}, CURRENT)


def hands_of(folder: Path) -> pd.DataFrame:
    manifest = pd.read_csv(folder / "hand_manifest.csv", dtype={"flags": str})
    ledger = pd.read_csv(folder / "landmarks/ledger.csv")
    with np.load(folder / "landmarks/features.npz") as data:
        return splits.build_table(manifest, ledger, data["instance_id"], data["labels"])


def test_split_is_deterministic_and_independent_of_row_order(tmp_path):
    dataset(tmp_path)
    hands = hands_of(tmp_path)
    first = splits.assign_groups(hands, RESERVED, CONFIG["ratios"], 42)
    shuffled = hands.sample(frac=1, random_state=1)
    assert splits.assign_groups(shuffled, RESERVED, CONFIG["ratios"], 42) == first
    assert splits.assign_groups(hands, RESERVED, CONFIG["ratios"], 43) != first


def test_groups_are_exclusive_complete_and_reserved_ones_train(tmp_path):
    dataset(tmp_path)
    summary = run(tmp_path)
    assert splits.passed(summary["checks"])
    tables = {n: pd.read_csv(tmp_path / "splits" / f) for n, f in splits.FILES.items()}
    groups = [set(t["split_group"]) for t in tables.values()]
    assert not (groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2])
    assert RESERVED <= groups[0]
    assert sum(len(t) for t in tables.values()) == 360  # failures are kept too
    assert 0.65 < len(tables["train"]) / 360 < 0.75
    for table in tables.values():
        assert set(table.loc[table["status"] == "ok", "label"]) == set(LABELS)
        assert table.loc[table["status"] != "ok", "feature_row"].isna().all()


def test_unknown_reserved_group_is_refused(tmp_path):
    dataset(tmp_path)
    with pytest.raises(splits.SplitError, match="reserved"):
        splits.assign_groups(hands_of(tmp_path), {"nope"}, CONFIG["ratios"], 42)


def test_verification_detects_a_group_in_two_partitions(tmp_path):
    dataset(tmp_path)
    hands = hands_of(tmp_path)
    tables = splits.partition_tables(
        hands, splits.assign_groups(hands, RESERVED, CONFIG["ratios"], 42))
    moved, tables["train"] = tables["train"].iloc[:1], tables["train"].iloc[1:]
    tables["test"] = pd.concat([tables["test"], moved])
    checks = splits.verify(hands, tables, RESERVED)
    assert checks["groups_in_two_partitions"] == 1 and not splits.passed(checks)


def test_loader_returns_aligned_rows(tmp_path):
    features = dataset(tmp_path)
    run(tmp_path)
    with np.load(features / "features.npz") as data:
        ids, labels = data["instance_id"], data["labels"]
    for name in ("train", "validation"):
        X, y, references = splits.load_partition(name, tmp_path / "splits", features, CURRENT)
        rows = X[:, 0].astype(int)
        assert X.shape == (len(y), 63) and X.dtype == np.float32
        assert (ids[rows] == references["instance_id"].to_numpy(str)).all()
        assert (labels[rows] == y).all()


def test_test_set_is_not_loaded_by_default(tmp_path):
    features = dataset(tmp_path)
    run(tmp_path)
    folder = tmp_path / "splits"
    with pytest.raises(splits.TestSetProtectedError):
        splits.load_partition("test", folder, features, CURRENT)
    with pytest.raises(splits.TestSetProtectedError):
        splits.load_final_test(folder, features, CURRENT)
    X, _, _ = splits.load_final_test(folder, features, CURRENT, confirm_final_evaluation=True)
    assert len(X) > 0


def test_rerun_confirms_and_incompatible_inputs_are_refused(tmp_path):
    features = dataset(tmp_path)
    first = run(tmp_path)
    again = run(tmp_path)
    assert again["split"] == "confirmed unchanged"
    assert again["partition_fingerprints"] == first["partition_fingerprints"]
    stored = (tmp_path / "splits/split.json").read_bytes()
    with pytest.raises(splits.SplitError, match="config"):
        run(tmp_path, seed=7)
    with pytest.raises(nz.SchemaMismatchError):
        splits.load_partition("train", tmp_path / "splits", features,
                              {**CURRENT, "schema_fingerprint": "other"})
    (tmp_path / "benchmark_groups.json").write_text(json.dumps(["G000"]))
    with pytest.raises(splits.SplitError, match="inputs"):
        run(tmp_path)
    assert (tmp_path / "splits/split.json").read_bytes() == stored


def test_altered_partition_or_feature_file_is_refused(tmp_path):
    features = dataset(tmp_path)
    run(tmp_path)
    folder = tmp_path / "splits"
    train = folder / "train.csv"
    original = train.read_bytes()
    train.write_bytes(original.replace(b"fist", b"palm", 1))
    with pytest.raises(splits.SplitError, match="altered"):
        splits.load_partition("train", folder, features, CURRENT)
    with pytest.raises(splits.SplitError, match="altered"):
        run(tmp_path)
    train.write_bytes(original)
    with (features / "features.npz").open("ab") as file:
        file.write(b"x")
    with pytest.raises(splits.SplitError, match="features.npz"):
        splits.load_partition("train", folder, features, CURRENT)
