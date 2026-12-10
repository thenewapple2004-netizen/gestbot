import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from gesturecontrol.dataset import splits
from gesturecontrol.evaluation import classification as cl
from gesturecontrol.features import geometry_features as gf
from gesturecontrol.features import normalization as nz
from gesturecontrol.models import experiments as ex
from gesturecontrol.models import random_forest as rf
from gesturecontrol.vision import isolation

ROOT = Path(__file__).resolve().parents[1]
CURRENT = {"schema_fingerprint": "s", "extraction_fingerprint": "e"}
CLASSES = ["fist", "no_gesture", "palm"]
BASELINE = "random_forest_baseline_v1"
JOBS = 1 if isolation.is_isolated() else 2


def straight_hand() -> np.ndarray:
    """Five straight fingers fanning out from the wrist, as one row of 63 values."""
    points = np.zeros((21, 3))
    for chain, angle in zip(gf.CHAINS, np.radians([150, 110, 90, 70, 50])):
        for step, joint in enumerate(chain, start=1):
            points[joint] = 0.5 * step * np.array([np.cos(angle), -np.sin(angle), 0])
    return points.reshape(1, 63).astype(np.float32)


def named(values: np.ndarray) -> dict:
    return dict(zip(gf.NAMES, values[0]))


def test_geometry_of_a_known_hand():
    features = named(gf.geometry_features(straight_hand()))
    assert len(gf.NAMES) == len(set(gf.NAMES)) == 33
    for finger in gf.FINGERS:
        assert features[f"straightness_{finger}"] == pytest.approx(1)
        assert features[f"angle_{finger}_joint1"] == pytest.approx(1)
    assert features["spread_index_middle"] == pytest.approx(20 / 180, abs=1e-6)
    assert features["dist_wrist_middle_tip"] == pytest.approx(2.0)
    assert features["dist_tips_index_middle"] == pytest.approx(4 * np.sin(np.radians(10)), abs=1e-6)


def test_geometry_ignores_rotation_and_mirroring_and_survives_degenerate_input():
    rng = np.random.default_rng(0)
    X = rng.normal(0, 1, (5, 63)).astype(np.float32)
    points = X.reshape(5, 21, 3)
    turn = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], np.float32)
    for changed in (points @ turn, points * np.array([-1, 1, 1], np.float32)):
        assert np.allclose(gf.geometry_features(changed.reshape(5, 63)),
                           gf.geometry_features(X), atol=1e-4)
    flat = gf.geometry_features(np.zeros((2, 63), np.float32))
    assert flat.dtype == np.float32 and not flat.any()


def test_transformations():
    X = np.random.default_rng(0).normal(0, 1, (2, 63)).astype(np.float32)
    kept = X.copy()
    mirrored = ex.apply(X, ["Left", "Right"], ex.full_transform({"mirror_left": True}))
    assert np.array_equal(mirrored[0, 0::3], -X[0, 0::3]) and np.array_equal(
        mirrored[0, 1::3], X[0, 1::3]) and np.array_equal(mirrored[1], X[1])
    assert np.array_equal(X, kept)  # the input is not modified
    flagged = ex.apply(X, ["Left", "Right"], ex.full_transform({"handedness_flag": True}))
    assert flagged.shape == (2, 64) and flagged[:, 63].tolist() == [0, 1]
    wide = ex.apply(X, None, ex.full_transform({"geometry": True}))
    assert wide.shape == (2, 96) and np.array_equal(wide[:, :63], X)
    assert len(ex.feature_names(ex.full_transform({"geometry": True}))) == 96
    for bad in (None, ["Left"], ["Left", "Both"]):
        with pytest.raises(rf.ModelError):
            ex.apply(X, bad, ex.full_transform({"mirror_left": True}))
    with pytest.raises(rf.ModelError):
        ex.full_transform({"rotate": True})


def test_paired_bootstrap_and_rejection_accounting():
    y = np.array(["fist", "fist", "palm", "no_gesture"])
    groups = np.array(["a", "b", "c", "d"])
    same = cl.paired_bootstrap(y, y, y, groups, CLASSES, resamples=100)
    assert same["macro_f1_difference_95"] == [0.0, 0.0]
    probabilities = np.array([[0.9, 0.05, 0.05], [0.1, 0.35, 0.55],
                              [0.2, 0.2, 0.6], [0.8, 0.15, 0.05]])
    table = cl.rejection_table(y, probabilities, CLASSES, [0.0, 0.7]).set_index("threshold")
    none, strict = table.loc[0.0], table.loc[0.7]
    assert (none.coverage, none.accepted_accuracy) == (1.0, 0.5)
    assert none.false_commands_from_no_gesture == 1 and none.wrong_gesture_commands == 1
    assert (strict.accepted, strict.rejected_correct, strict.rejected_incorrect) == (2, 1, 1)
    assert strict.false_commands_from_no_gesture == 1 and strict.wrong_gesture_commands == 0
    assert strict.correct_gesture_acceptance == pytest.approx(1 / 3)


def row(**values):
    return {"accuracy": 0.96, "macro_f1": 0.96, "no_gesture_recall": 0.98, "false_commands": 9,
            "model_bytes": 100, "one_hand_median_ms": 8.0,
            "macro_f1_difference_95": [-0.001, 0.001], **values}


def test_decision_rules():
    rules = json.loads((ROOT / "configs/experiments.json").read_text())["rules"]
    baseline = row()
    assert ex.supported(row(macro_f1_difference_95=[0.001, 0.004]), baseline, rules)
    assert ex.supported(row(macro_f1=0.958, model_bytes=70), baseline, rules)
    assert not ex.supported(row(), baseline, rules)
    assert not ex.supported(row(macro_f1_difference_95=[0.001, 0.004], false_commands=13),
                            baseline, rules)
    rows = {"baseline": baseline, "small": row(macro_f1=0.958, model_bytes=60),
            "best": row(macro_f1=0.9605, model_bytes=200),
            "noisy": row(macro_f1=0.99, false_commands=40, model_bytes=1)}
    assert ex.select(rows, rules)["selected"] == "small"
    merged = ex.combine(["E1", "E5", "E6"], {
        "E1": {"params": {"min_samples_leaf": 2}}, "E5": {"transform": {"mirror_left": True}},
        "E6": {"transform": {"handedness_flag": True}}},
        {"E5": {"macro_f1": 0.97}, "E6": {"macro_f1": 0.96}})
    assert merged["from"] == ["E1", "E5"] and merged["transform"] == {"mirror_left": True}


def project(tmp_path: Path):
    rng = np.random.default_rng(0)
    y = np.array(CLASSES * 60)
    X = (rng.normal(0, 0.6, (len(y), 63))
         + np.array([CLASSES.index(v) for v in y])[:, None]).astype(np.float32)
    ids = np.array([f"i{n}" for n in range(len(y))])
    features, split = tmp_path / "landmarks", tmp_path / "splits"
    features.mkdir()
    split.mkdir()
    np.savez_compressed(features / "features.npz", features=X, labels=y, instance_id=ids,
                        feature_names=np.array(nz.FEATURE_NAMES))
    parts = {"train": range(0, 120), "validation": range(120, 180)}
    for name, wanted in parts.items():
        lines = ["instance_id,split_group,image_id,label,status,feature_row"]
        lines += [f"{ids[n]},G{n // 3},m{n},{y[n]},ok,{n}" for n in wanted]
        (split / f"{name}.csv").write_bytes(("\n".join(lines) + "\n").encode())
    pd.DataFrame({
        "instance_id": ids, "status": "ok", "handedness": np.resize(["Left", "Right"], len(y)),
        "handedness_score": 0.7, "width_px": 50, "height_px": 60, "flags": "",
        "image_id": [f"m{n}" for n in range(len(y))]}).to_csv(features / "ledger.csv", index=False)
    record = {"features": CURRENT, "algorithm": "a", "config": {},
              "inputs": {"features.npz": splits.sha256_file(features / "features.npz")},
              "partition_fingerprints": {n: splits.sha256_file(split / f"{n}.csv") for n in parts}}
    (split / "split.json").write_text(json.dumps(record))
    base = rf.load_training_config(ROOT / "configs/random_forest.json")
    base.update(labels=CLASSES, n_jobs=JOBS)
    base["params"] = {**base["params"], "n_estimators": 5}
    model = rf.train(X[:120], y[:120], base["params"], 1)
    rf.save_model(model, tmp_path / "models", base, CURRENT, record, {"seconds": 0})
    plan = json.loads((ROOT / "configs/experiments.json").read_text())
    plan["experiments"]["E3"]["params"] = {"n_estimators": 8}
    return features, split, base, plan


def script():
    spec = importlib.util.spec_from_file_location(
        "run_experiments", ROOT / "scripts/run_experiments.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_experiments_run_reproducibly_without_test_data(tmp_path, monkeypatch):
    features, split, base, plan = project(tmp_path)
    asked = []
    for name in ("load_partition", "load_accounting"):
        real = getattr(splits, name)
        monkeypatch.setattr(splits, name,
                            lambda part, *rest, real=real: asked.append(part) or real(part, *rest))
    monkeypatch.setattr(splits, "load_final_test",
                        lambda *a, **k: pytest.fail("test set requested"))
    module = script()
    before = (tmp_path / "models" / f"{BASELINE}.joblib").read_bytes()
    arguments = (features, split, tmp_path / "models", tmp_path / "models/experiments")
    first = module.run(*arguments, tmp_path / "a", CURRENT, base, plan, rounds=1, calls=2)
    second = module.run(*arguments, tmp_path / "b", CURRENT, base, plan, rounds=1, calls=2)
    assert set(asked) == {"train", "validation"}
    assert (tmp_path / "models" / f"{BASELINE}.joblib").read_bytes() == before
    names = set(first["models"]) - {"E8"}
    assert names == {"baseline", *plan["experiments"]}
    for name in names - {"baseline"}:
        assert second["models"][name]["reproduced"]
        assert second["models"][name]["model_sha256"] == first["models"][name]["model_sha256"]
    assert first["models"]["E4"]["input_features"] == 96
    assert first["models"]["E6"]["input_features"] == 64
    subgroup = pd.read_csv(tmp_path / "a/baseline_subgroup_metrics_v2.csv")
    assert (subgroup["gesture_samples"] <= subgroup["samples"]).all()

    folder = tmp_path / "models/experiments"
    candidate = ex.load_candidate(folder, "random_forest_exp_e4_v1", CURRENT)
    X = np.zeros((1, 63), np.float32)
    assert candidate.predict_proba(X).shape == (1, 3)
    with pytest.raises(rf.ModelError, match="transformed"):
        rf.load_model(folder, "random_forest_exp_e4_v1", CURRENT)
    monkeypatch.setattr(gf, "EPSILON", 1e-3)
    with pytest.raises(nz.SchemaMismatchError, match="transformation"):
        ex.load_candidate(folder, "random_forest_exp_e4_v1", CURRENT)
