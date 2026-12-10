import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from gesturecontrol.dataset import splits
from gesturecontrol.features import normalization as nz
from gesturecontrol.models import random_forest as rf
from gesturecontrol.vision import isolation

ROOT = Path(__file__).resolve().parents[1]
CURRENT = {"schema_fingerprint": "s", "extraction_fingerprint": "e"}
LABELS = ["fist", "palm", "one"]
STEM = "random_forest_baseline_v1"
# The sandbox refuses the named pipe that Joblib needs for more than one job.
JOBS = 1 if isolation.is_isolated() else 2


def config(**params):
    value = rf.load_training_config(ROOT / "configs/random_forest.json")
    value["params"] = {**value["params"], "n_estimators": 8, **params}
    value["pilot"] = {"samples": 60, "n_estimators": 3}
    value["labels"] = LABELS
    value["n_jobs"] = JOBS
    return value


def script():
    spec = importlib.util.spec_from_file_location(
        "train_random_forest", ROOT / "scripts/train_random_forest.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def synthetic():
    """Three well separated classes, 63 float32 columns, wrist columns zero."""
    y = np.array(LABELS * 40)
    X = np.random.default_rng(0).normal(0, 0.2, (len(y), 63)).astype(np.float32)
    X += np.array([LABELS.index(v) for v in y], np.float32)[:, None]
    X[:, :3] = 0
    return X, y


def folders(tmp_path: Path):
    """A features file and a split that has no validation or test files at all."""
    X, y = synthetic()
    ids = np.array([f"i{n}" for n in range(len(y))])
    features, split = tmp_path / "landmarks", tmp_path / "splits"
    features.mkdir()
    split.mkdir()
    np.savez(features / "features.npz", features=X, labels=y, instance_id=ids,
             feature_names=np.array(nz.FEATURE_NAMES))
    rows = ["instance_id,split_group,image_id,label,status,feature_row"] + [
        f"{ids[n]},G{n},m{n},{y[n]},ok,{n}" for n in range(len(y))]
    (split / "train.csv").write_bytes(("\n".join(rows) + "\n").encode())
    (split / "split.json").write_text(json.dumps({
        "features": CURRENT, "algorithm": "a", "config": {},
        "inputs": {"features.npz": splits.sha256_file(features / "features.npz")},
        "partition_fingerprints": {"train": splits.sha256_file(split / "train.csv")}}))
    return features, split


def saved(tmp_path: Path):
    X, y = synthetic()
    model = rf.train(X, y, config()["params"], JOBS)
    record = {"inputs": {}, "partition_fingerprints": {"train": "t"}, "algorithm": "a",
              "config": {}}
    rf.save_model(model, tmp_path, config(), CURRENT, record, {})
    return model, X, y


def test_tracked_configuration_is_the_approved_baseline():
    value = rf.load_training_config(ROOT / "configs/random_forest.json")
    assert value["params"] == {
        "n_estimators": 100, "criterion": "gini", "max_depth": None, "min_samples_split": 2,
        "min_samples_leaf": 1, "max_features": "sqrt", "bootstrap": True,
        "class_weight": None, "random_state": 42}
    assert value["n_jobs"] == 2 and len(value["labels"]) == 19


@pytest.mark.parametrize("name, value", [
    ("n_estimators", 0), ("criterion", "mse"), ("max_depth", 0), ("min_samples_leaf", 1.5),
    ("bootstrap", "yes"), ("random_state", None)])
def test_invalid_configuration_is_rejected(name, value):
    with pytest.raises(rf.ModelError, match=name):
        rf.validate_config(config(**{name: value}))


def test_unknown_parameter_is_rejected():
    with pytest.raises(rf.ModelError, match="exactly"):
        rf.validate_config(config(extra=1))


def test_training_data_is_validated():
    X, y = synthetic()
    rf.validate_training_data(X, y, LABELS)
    broken = X.copy()
    broken[0, 5] = np.nan
    for bad_x, bad_y in ((broken, y), (X[:, :62], y), (X.astype(np.float64), y), (X, y[:-1])):
        with pytest.raises((rf.ModelError, nz.SchemaMismatchError)):
            rf.validate_training_data(bad_x, bad_y, LABELS)
    with pytest.raises(rf.ModelError, match="missing"):
        rf.validate_training_data(X, y, LABELS + ["rock"])
    with pytest.raises(rf.ModelError, match="unknown"):
        rf.validate_training_data(X, y, LABELS[:2])


def test_pilot_sample_is_reproducible_and_has_every_class():
    _, y = synthetic()
    first = rf.pilot_indices(y, 12, 42)
    assert (first == rf.pilot_indices(y, 12, 42)).all()
    assert set(y[first]) == set(LABELS) and len(set(first)) == len(first) == 12


@pytest.mark.skipif(JOBS == 1, reason="the sandbox allows one job only")
def test_training_is_deterministic_for_any_number_of_jobs():
    X, y = synthetic()
    one, two = (rf.train(X, y, config()["params"], jobs) for jobs in (1, 2))
    two.n_jobs = 1
    assert np.array_equal(one.predict_proba(X), two.predict_proba(X))
    assert rf.structure(one) == rf.structure(two)


def test_saved_model_loads_and_predicts(tmp_path):
    model, X, _ = saved(tmp_path)
    loaded = rf.load_model(tmp_path, STEM, CURRENT)
    probabilities = loaded.predict_proba(X)
    model.n_jobs = 1
    assert np.array_equal(probabilities, model.predict_proba(X))
    assert probabilities.shape == (len(X), 3) and np.allclose(probabilities.sum(axis=1), 1)
    assert list(loaded.classes_) == sorted(LABELS) == loaded.metadata["classes"]
    assert (loaded.predict(X) == loaded.classes_[probabilities.argmax(axis=1)]).all()
    assert loaded.predict_proba(X[0]).shape == (1, 3)
    assert loaded.metadata["model_sha256"] == splits.sha256_file(tmp_path / f"{STEM}.joblib")


def test_invalid_inputs_are_rejected(tmp_path):
    _, X, _ = saved(tmp_path)
    loaded = rf.load_model(tmp_path, STEM, CURRENT)
    infinite = X[:2].copy()
    infinite[0, 3] = np.inf
    for bad in (infinite, X[:2, :10], X[:2].astype(np.float64), X[:2].tolist()):
        with pytest.raises(nz.SchemaMismatchError):
            loaded.predict_proba(bad)


def test_mismatches_are_refused_before_unpickling(tmp_path, monkeypatch):
    saved(tmp_path)

    def never(*_):
        raise AssertionError("the file must not be unpickled")

    monkeypatch.setattr(rf.joblib, "load", never)
    for key in ("schema_fingerprint", "extraction_fingerprint"):
        with pytest.raises(nz.SchemaMismatchError):
            rf.load_model(tmp_path, STEM, {**CURRENT, key: "other"})
    with (tmp_path / f"{STEM}.joblib").open("ab") as file:
        file.write(b"x")
    with pytest.raises(rf.ModelError, match="checksum"):
        rf.load_model(tmp_path, STEM, CURRENT)


def test_existing_model_is_not_overwritten(tmp_path):
    saved(tmp_path)
    with pytest.raises(rf.ModelError, match="already exists"):
        saved(tmp_path)


def test_baseline_training_needs_only_the_training_partition(tmp_path, monkeypatch):
    features, split = folders(tmp_path)
    asked = []
    real = splits.load_partition
    monkeypatch.setattr(splits, "load_partition",
                        lambda name, *rest: asked.append(name) or real(name, *rest))
    monkeypatch.setattr(splits, "load_final_test",
                        lambda *a, **k: pytest.fail("test set requested"))
    module = script()
    arguments = (CURRENT, features, split, config(), tmp_path / "models", tmp_path / "out")
    full_run = argparse.Namespace(pilot=False)
    with pytest.raises(rf.ModelError, match="pilot"):
        module.run(full_run, *arguments)
    assert module.run(argparse.Namespace(pilot=True), *arguments)["passed"]
    first = module.run(full_run, *arguments)
    again = module.run(full_run, *arguments)
    assert first["passed"] and first["stored_model"] == "saved"
    assert again["passed"] and again["stored_model"] == "confirmed by retraining"
    assert again["model_sha256"] == first["model_sha256"]
    assert set(asked) == {"train"}
