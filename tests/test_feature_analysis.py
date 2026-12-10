"""Everything here is synthetic and lives in a temporary folder."""

import importlib.util
import json

import numpy as np
import pandas as pd
import pytest

from gesturecontrol.dataset import landmarks
from gesturecontrol.evaluation import feature_analysis as fa
from gesturecontrol.features import normalization as nz
from gesturecontrol.features.synthetic import as_landmarks, hand
from gesturecontrol.vision.config import REPOSITORY, load_config

CURRENT = nz.feature_metadata(*load_config())
HANDS = 12


def script():
    spec = importlib.util.spec_from_file_location(
        "analyze_features", REPOSITORY / "scripts/analyze_features.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def build(folder, processed=HANDS):
    """Write a tiny dataset with the real export code, `processed` hands of it."""
    rows, rng = [], np.random.default_rng(0)
    for i in range(HANDS):
        rows.append({
            "instance_id": f"i{i:02d}", "image_id": f"m{i:02d}", "image_path": f"{i}.jpg",
            "hand_index": 0, "label": ["fist", "palm", "no_gesture"][i % 3], "hand_role": "target",
            "participant_id": f"p{i // 2}", "split_group": f"G{i // 4}",
            "flags": "small_hand" if i % 4 == 3 else "", "image_width": 640, "image_height": 480,
            "width_px": 50.0, "height_px": 60.0, "status": "include"})
    manifest = pd.DataFrame(rows)
    folder.mkdir(parents=True, exist_ok=True)
    database = landmarks.open_checkpoint(folder / "checkpoint.sqlite", {"manifest_sha256": "x"})
    for i, row in enumerate(manifest.head(processed).itertuples()):
        record = landmarks._hand(row, "ok", "")
        if i % 4 == 3:
            record.update(status="not_detected", reason="no_detection")
        else:
            shape = as_landmarks(hand() + rng.normal(0, 3, (21, 3)), 640, 480).astype(np.float32)
            record.update(handedness=["Left", "Right"][i % 2], handedness_score=0.9, palm_px=90.0,
                          features=nz.feature_vector(shape, 640, 480).tobytes(),
                          landmarks=shape.tobytes())
        landmarks.save(database, {"image_id": row.image_id, "unmatched": 0, "ambiguous": 0,
                                  "error": ""}, [record])
    landmarks.export(database, folder, manifest, {"G0"},
                     {"features": CURRENT, "fingerprints": {"manifest_sha256": "x"}})
    database.close()
    done = set(manifest.head(processed)["image_id"])
    return manifest, {"checks": landmarks.verify(folder, manifest, done)}


def finished(folder):
    manifest, check = build(folder)
    (folder / "full_check.json").write_text(json.dumps(check), encoding="utf-8")
    return manifest


def test_unfinished_or_pilot_output_is_refused_without_reading_it(tmp_path, monkeypatch):
    manifest, check = build(tmp_path, processed=5)
    monkeypatch.setattr(fa, "load", lambda folder: pytest.fail("incomplete output was read"))
    with pytest.raises(fa.IncompleteExtractionError, match="not finished"):
        script().analyse(tmp_path, manifest, CURRENT, tmp_path / "out")
    # Even with a check file, missing hands are refused.
    (tmp_path / "full_check.json").write_text(json.dumps(check), encoding="utf-8")
    with pytest.raises(fa.IncompleteExtractionError, match="Only 5 of 12"):
        fa.require_complete(tmp_path, HANDS)
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("damage,message", [
    (lambda f: (f / "checkpoint.sqlite-journal").write_text("x"), "being written"),
    (lambda f: (f / "ledger.csv").unlink(), "Missing output"),
    (lambda f: (f / "metadata.csv").write_text("truncated"), "changed since"),
    (lambda f: (f / "full_check.json").write_text('{"checks": {"a": false}}'), "checks failed"),
])
def test_damaged_output_is_refused(tmp_path, damage, message):
    finished(tmp_path)
    fa.require_complete(tmp_path, HANDS)
    damage(tmp_path)
    with pytest.raises(fa.IncompleteExtractionError, match=message):
        fa.require_complete(tmp_path, HANDS)


def test_full_analysis_on_synthetic_data(tmp_path):
    manifest = finished(tmp_path / "in")
    summary = script().analyse(tmp_path / "in", manifest, CURRENT, tmp_path / "out")
    integrity = summary["integrity"]
    assert integrity["shape"] == [9, 63] and integrity["dtype"] == "float32"
    assert integrity["nan_values"] == integrity["infinite_values"] == 0
    assert integrity["rows_aligned_with_metadata"] and integrity["labels_equal_manifest"]
    assert summary["constant_features"] == ["x0", "y0", "z0"] + [
        f"z{i}" for i in range(1, 21) if f"z{i}" in summary["constant_features"]]
    leakage = summary["schema_and_leakage"]
    assert leakage["fingerprints_match_current_code"] and leakage["columns"] == 63
    assert leakage["feature_names_are_the_63_coordinates"]
    assert leakage["unexpected_arrays_in_feature_file"] == []
    assert leakage["metadata_columns_used_as_features"] == []
    assert summary["retention"]["split_groups"] == {"before": 3, "after": 3, "lost": 0}
    assert summary["development_rows"] == 3
    sources = summary["sources"]
    assert sources["checkpoint_hands"] == 12 and sources["ledger_equals_checkpoint"]
    assert sources["landmark_rows_aligned"]
    assert sources["features_rebuilt_from_landmarks_identical"]
    assert summary["geometry"]["wrist_values_not_zero"] == 0
    assert summary["geometry"]["palm_size_min"] == summary["geometry"]["palm_size_max"] == 1.0
    for name in ("correlation", "distributions", "class_distribution", "success_by_label",
                 "variance", "success_by_size", "failure_reasons", "handedness"):
        assert (tmp_path / "out" / f"{name}.png").stat().st_size > 1000
    classes = pd.read_csv(tmp_path / "out/classes.csv", index_col="label")
    assert classes["before"].sum() == 12 and classes["after"].sum() == 9


def test_bad_values_duplicates_and_misalignment_are_reported(tmp_path):
    manifest = finished(tmp_path)
    data = fa.load(tmp_path)
    data["features"][1] = data["features"][8]  # same vector, different split group
    data["features"][2, 5] = np.nan
    data["labels"] = np.roll(data["labels"], 1)
    result = fa.integrity(data, manifest)
    assert result["nan_values"] == 1
    assert result["identical_vectors_across_split_groups"] == 1
    assert not result["rows_aligned_with_metadata"] and not result["labels_equal_manifest"]


def test_constant_correlation_and_imbalance_calculations():
    X = np.zeros((50, 63), np.float32)
    X[:, 3] = np.arange(50)
    X[:, 4] = 2 * X[:, 3]
    X[:, 6] = np.random.default_rng(1).normal(size=50)
    stats = fa.feature_statistics(X)
    assert not stats.loc[3, "constant"] and stats.loc[0, "constant"]
    assert stats.loc[9, "constant"] and not stats.loc[9, "expected_constant"]
    matrix, high = fa.correlation(X)
    assert list(matrix.columns) == ["x1", "y1", "x2"] and high[0][:2] == ("x1", "y1")
    ledger = pd.DataFrame({"label": ["a"] * 4 + ["b"] * 2 + ["no_gesture"] * 6,
                           "status": ["ok", "ok", "ok", "ok", "ok", "x"] + ["ok"] * 3 + ["x"] * 3})
    table = fa.class_table(ledger)
    assert table.loc["b", "failure_rate"] == 0.5
    assert fa.imbalance(table) == {
        "before": {"largest_over_smallest_gesture": 2.0, "no_gesture_over_mean_gesture": 2.0},
        "after": {"largest_over_smallest_gesture": 4.0, "no_gesture_over_mean_gesture": 1.2}}


def test_changed_feature_definition_is_detected(tmp_path):
    finished(tmp_path)
    data = fa.load(tmp_path)
    other = {**CURRENT, "schema_fingerprint": "0" * 16}
    assert not fa.separation(data, other)["fingerprints_match_current_code"]


def test_rows_outside_development_groups_do_not_affect_feature_statistics(tmp_path, monkeypatch):
    manifest = finished(tmp_path / "in")
    module = script()
    module.analyse(tmp_path / "in", manifest, CURRENT, tmp_path / "a")
    real_load = fa.load

    def changed(folder):
        data = real_load(folder)
        outside = ~data["metadata"]["in_benchmark_group"].to_numpy(bool)
        data["features"][outside] *= 100
        return data

    monkeypatch.setattr(fa, "load", changed)
    module.analyse(tmp_path / "in", manifest, CURRENT, tmp_path / "b")
    for name in ("feature_statistics_development.csv", "correlation_development.csv"):
        assert (tmp_path / "a" / name).read_text() == (tmp_path / "b" / name).read_text()
