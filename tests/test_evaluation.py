import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from gesturecontrol.dataset import splits
from gesturecontrol.evaluation import classification as cl
from gesturecontrol.features import normalization as nz
from gesturecontrol.models import random_forest as rf

ROOT = Path(__file__).resolve().parents[1]
CURRENT = {"schema_fingerprint": "s", "extraction_fingerprint": "e"}
CLASSES = ["fist", "no_gesture", "palm"]
# Rows true, columns predicted: fist 3+1, no_gesture 1+2+1, palm 2.
Y = np.array(["fist"] * 4 + ["no_gesture"] * 4 + ["palm"] * 2)
PREDICTED = np.array(["fist", "fist", "fist", "palm", "fist", "no_gesture", "no_gesture", "palm",
                      "palm", "no_gesture"])


def script():
    spec = importlib.util.spec_from_file_location(
        "evaluate_baseline", ROOT / "scripts/evaluate_baseline.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_confusion_matrix_follows_the_given_class_order():
    matrix = cl.confusion(Y, PREDICTED, CLASSES)
    assert matrix.to_numpy().tolist() == [[3, 0, 1], [1, 2, 1], [0, 1, 1]]
    assert list(matrix.index) == list(matrix.columns) == CLASSES
    assert np.allclose(cl.row_normalized(matrix).sum(axis=1), 1)


def test_metrics_match_a_hand_calculation():
    table = cl.per_class(Y, PREDICTED, CLASSES)
    fist = table.loc["fist"]
    assert (fist.true_positive, fist.false_positive, fist.false_negative) == (3, 1, 1)
    assert fist.precision == fist.recall == fist.f1 == 0.75
    probabilities = np.full((10, 3), 0.2)
    probabilities[np.arange(10), [CLASSES.index(p) for p in PREDICTED]] = 0.6
    result = cl.overall(Y, probabilities, CLASSES)
    assert (result["correct"], result["incorrect"], result["accuracy"]) == (6, 4, 0.6)
    assert result["balanced_accuracy"] == pytest.approx((0.75 + 0.5 + 0.5) / 3)
    assert result["weighted_recall"] == pytest.approx(0.6)
    assert result["log_loss"] == pytest.approx(-(6 * np.log(0.6) + 4 * np.log(0.2)) / 10)
    with pytest.raises(ValueError):
        cl.overall(Y, probabilities, ["palm", "fist", "no_gesture"])


def test_no_gesture_and_pair_counts():
    matrix = cl.confusion(Y, PREDICTED, CLASSES)
    report = cl.no_gesture_report(matrix)
    assert report["classified_as_a_gesture"] == 2 and report["false_activation_rate"] == 0.5
    assert report["intentional_classified_as_no_gesture"] == 1
    assert report["share_of_gesture_predictions_that_were_no_gesture"] == pytest.approx(2 / 7)
    pair = cl.pair_counts(matrix, [("fist", "palm"), ("rock", "palm")])
    assert pair.to_dict("records") == [
        {"a": "fist", "b": "palm", "a_as_b": 1, "a_total": 4, "b_as_a": 0, "b_total": 2}]


def test_missed_detections_count_as_failures():
    accounting = pd.DataFrame({
        "instance_id": ["a", "b", "c", "d"], "label": ["fist", "fist", "palm", "palm"],
        "status": ["ok", "not_detected", "ok", "ok"]})
    summary, table = cl.detection_aware(accounting, {"a", "c"})
    assert summary["detection_aware_accuracy"] == 0.5
    assert summary["accuracy_on_extracted"] == pytest.approx(2 / 3)
    assert table.loc["fist", "detection_aware_recall"] == 0.5
    with pytest.raises(ValueError):
        cl.detection_aware(accounting, {"b"})


def test_group_bootstrap_is_reproducible_and_resamples_groups():
    groups = np.array([f"g{i // 2}" for i in range(len(Y))])
    first = cl.group_bootstrap(Y, PREDICTED, groups, CLASSES, resamples=200)
    assert first == cl.group_bootstrap(Y, PREDICTED, groups, CLASSES, resamples=200)
    assert first["groups"] == 5 and first["accuracy_95"][0] <= 0.6 <= first["accuracy_95"][1]
    # One group holding every hand leaves nothing to vary.
    single = cl.group_bootstrap(Y, PREDICTED, np.full(10, "g"), CLASSES, resamples=50)
    assert single["accuracy_95"] == [0.6, 0.6]


def test_read_rows_returns_only_the_requested_rows(tmp_path):
    values = np.arange(60, dtype=np.float32).reshape(20, 3)
    names = np.array([f"n{i}" for i in range(20)])
    rows = np.array([17, 2, 9])
    for save in (np.savez, np.savez_compressed):
        save(tmp_path / "a.npz", values=values, names=names)
        assert np.array_equal(splits.read_rows(tmp_path / "a.npz", "values", rows), values[rows])
        assert (splits.read_rows(tmp_path / "a.npz", "names", rows) == names[rows]).all()
    with pytest.raises(splits.SplitError):
        splits.read_rows(tmp_path / "a.npz", "values", np.array([20]))


def project(tmp_path: Path):
    """Features, a split without any test file, and a model trained on its train rows."""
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
    for name, rows in parts.items():
        lines = ["instance_id,split_group,image_id,label,status,feature_row"]
        lines += [f"{ids[n]},G{n // 3},m{n},{y[n]},ok,{n}" for n in rows]
        if name == "validation":
            lines.append("missed,G999,m999,palm,not_detected,")
        (split / f"{name}.csv").write_bytes(("\n".join(lines) + "\n").encode())
    ledger = pd.DataFrame({
        "instance_id": list(ids) + ["missed"], "status": ["ok"] * len(y) + ["not_detected"],
        "handedness": "Left", "handedness_score": 0.9, "width_px": 50, "height_px": 60,
        "flags": "", "image_id": [f"m{n}" for n in range(len(y))] + ["m999"]})
    ledger.to_csv(features / "ledger.csv", index=False)
    record = {"features": CURRENT, "algorithm": "a", "config": {},
              "inputs": {"features.npz": splits.sha256_file(features / "features.npz")},
              "partition_fingerprints": {
                  n: splits.sha256_file(split / f"{n}.csv") for n in parts}}
    (split / "split.json").write_text(json.dumps(record))
    config = rf.load_training_config(ROOT / "configs/random_forest.json")
    config["params"] = {**config["params"], "n_estimators": 5}
    config["labels"] = CLASSES
    model = rf.train(X[:120], y[:120], config["params"], 1)
    rf.save_model(model, tmp_path / "models", config, CURRENT, record, {})
    return features, split


def run(tmp_path, features, split, current=CURRENT):
    return script().evaluate(features, split, tmp_path / "models", tmp_path / "out", current,
                             1.0, jobs=(1,), scale=0.02)


def test_evaluation_uses_validation_only_and_never_fits(tmp_path, monkeypatch):
    features, split = project(tmp_path)
    asked = []
    for name in ("load_partition", "load_accounting"):
        real = getattr(splits, name)
        monkeypatch.setattr(splits, name,
                            lambda part, *rest, real=real: asked.append(part) or real(part, *rest))
    monkeypatch.setattr(splits, "load_final_test",
                        lambda *a, **k: pytest.fail("test set requested"))
    monkeypatch.setattr(rf.RandomForestClassifier, "fit",
                        lambda *a, **k: pytest.fail("evaluation fitted a model"))
    model_file = tmp_path / "models/random_forest_baseline_v1.joblib"
    before = model_file.read_bytes()
    summary = run(tmp_path, features, split)
    assert set(asked) == {"validation"} and model_file.read_bytes() == before
    assert summary["metrics"]["samples"] == 60
    assert summary["detection_aware"]["annotated_hands"] == 61
    predictions = pd.read_csv(tmp_path / "out/validation_predictions.csv")
    assert len(predictions) == 60 and set(predictions["instance_id"]) == {
        f"i{n}" for n in range(120, 180)}
    for name in ("classification_report.csv", "confusion_matrix.csv", "subgroup_metrics.csv",
                 "inference_benchmark.json", "evaluation_summary.json", "confusion_matrix.png",
                 "confusion_matrix_normalized.png", "f1_by_class.png", "precision_recall.png"):
        assert (tmp_path / "out" / name).stat().st_size > 0
    with pytest.raises(splits.TestSetProtectedError):
        splits.load_accounting("test", split)


def test_incompatible_model_is_refused(tmp_path):
    features, split = project(tmp_path)
    with pytest.raises(nz.SchemaMismatchError):
        run(tmp_path, features, split, {**CURRENT, "schema_fingerprint": "other"})
    record = json.loads((split / "split.json").read_text())
    record["partition_fingerprints"]["train"] = "other"
    (split / "split.json").write_text(json.dumps(record))
    with pytest.raises(rf.ModelError, match="not trained on this split"):
        run(tmp_path, features, split)
    assert not (tmp_path / "out").exists()
