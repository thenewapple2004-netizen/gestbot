"""Live recognition with a tiny stand-in model: no camera, no MediaPipe, no real data."""

import json

import cv2
import numpy as np
import pytest

from gesturecontrol.features import normalization as nz
from gesturecontrol.features.synthetic import as_landmarks, hand as synthetic_hand
from gesturecontrol.models import experiments as ex
from gesturecontrol.models import random_forest as rf
from gesturecontrol.models.recognizer import Recognition, Recognizer, load_settings
from gesturecontrol.vision import guided
from gesturecontrol.vision import hand_landmarker as hl
from gesturecontrol.vision.config import REPOSITORY
from gesturecontrol.vision.live_recognition import RecognitionPipeline
from gesturecontrol.vision.pipeline import HandPreviewSettings

CURRENT = {"schema_fingerprint": "s", "extraction_fingerprint": "e"}
CLASSES = ["fist", "no_gesture", "palm"]
FRAME = np.zeros((480, 640, 3), np.uint8)


def detected(side="Right", seed=0) -> hl.DetectedHand:
    points = synthetic_hand() + np.random.default_rng(seed).normal(0, 3, (21, 3))
    landmarks = as_landmarks(points, 640, 480).astype(np.float32)
    return hl.DetectedHand(side, 0.9, landmarks, None)


@pytest.fixture
def model(tmp_path):
    """A saved candidate with the E8 transformation, and the settings that select it."""
    rng = np.random.default_rng(0)
    y = np.array(CLASSES * 30)
    X = (rng.normal(0, 0.5, (len(y), 63))
         + np.array([CLASSES.index(v) for v in y])[:, None]).astype(np.float32)
    transform = ex.full_transform({"geometry": True, "mirror_left": True})
    config = rf.load_training_config(REPOSITORY / "configs/random_forest.json")
    config.update(labels=CLASSES, name="stand_in", version="v1")
    config["params"] = {**config["params"], "n_estimators": 10}
    side = np.resize(["Left", "Right"], len(y))
    forest = rf.train(ex.apply(X, side, transform), y, config["params"], 1)
    record = {"inputs": {}, "partition_fingerprints": {"train": "t"}, "algorithm": "a",
              "config": {}}
    metadata = rf.save_model(forest, tmp_path, config, CURRENT, record, {},
                             ex.transform_metadata(transform))
    settings = {**load_settings(), "model": "stand_in_v1", "classes": CLASSES, "trees": 10,
                "model_sha256": metadata["model_sha256"],
                "transform_fingerprint": metadata["transform_fingerprint"]}
    return tmp_path, settings


def recognizer_of(model) -> Recognizer:
    folder, settings = model
    return Recognizer(settings, CURRENT, folder)


def test_selected_model_is_pinned():
    settings = load_settings()
    assert settings["model"] == "random_forest_exp_e8_v1" and settings["threshold"] == 0.8
    assert settings["input_features"] == 96 and len(settings["classes"]) == 19
    names = ex.transform_metadata(ex.full_transform(settings["transform"]))
    assert names["transform_fingerprint"] == settings["transform_fingerprint"]


@pytest.mark.parametrize("change", [
    {"model_sha256": "0" * 64}, {"transform_fingerprint": "other"}, {"trees": 99},
    {"classes": CLASSES[::-1]}, {"input_features": 63}, {"model": "missing_v1"}])
def test_incompatible_model_is_refused(model, change):
    folder, settings = model
    with pytest.raises(rf.ModelError):
        Recognizer({**settings, **change}, CURRENT, folder)


def test_incompatible_features_are_refused(model):
    folder, settings = model
    with pytest.raises(nz.SchemaMismatchError):
        Recognizer(settings, {**CURRENT, "extraction_fingerprint": "x"}, folder)


@pytest.mark.parametrize("side", ["Left", "Right"])
def test_live_probabilities_equal_the_offline_ones(model, side):
    recognizer = recognizer_of(model)
    hand = detected(side, seed=3)
    (result,) = recognizer.recognize([hand], 640, 480)
    X = nz.feature_vector(hand.landmarks, 640, 480)[None]
    offline = ex.load_candidate(model[0], "stand_in_v1", CURRENT).predict_proba(X, [side])
    assert np.array_equal(result.probabilities, offline[0])
    assert result.label == CLASSES[offline.argmax()] and result.score == offline.max()
    assert recognizer.model.n_jobs == 1 and recognizer.model.n_features_in_ == 96


@pytest.mark.parametrize("rows", [1, 2, 300])
def test_direct_tree_sum_equals_scikit_learn_exactly(model, rows):
    recognizer = recognizer_of(model)
    X = np.random.default_rng(rows).normal(0, 1.5, (rows, 96)).astype(np.float32)
    assert np.array_equal(recognizer.predict_proba(X), recognizer.model.predict_proba(X))


@pytest.mark.parametrize("bad", [np.zeros((1, 95)), np.zeros(96), np.full((1, 96), np.nan)])
def test_direct_tree_sum_refuses_bad_inputs(model, bad):
    with pytest.raises(rf.ModelError):
        recognizer_of(model).predict_proba(bad.astype(np.float32))


def test_model_file_is_loaded_once_per_recognizer(model, monkeypatch):
    loads, real = [], rf.joblib.load
    monkeypatch.setattr(rf.joblib, "load", lambda path: loads.append(path) or real(path))
    recognizer = recognizer_of(model)
    for _ in range(3):
        recognizer.recognize([detected()], 640, 480)
    assert len(loads) == 1


def test_two_hands_use_one_batched_call(model, monkeypatch):
    recognizer = recognizer_of(model)
    calls = []
    real = recognizer.predict_proba
    monkeypatch.setattr(recognizer, "predict_proba",
                        lambda X: calls.append(X.shape) or real(X))
    both = recognizer.recognize([detected("Left", 1), detected("Right", 2)], 640, 480)
    single = [recognizer.recognize([h], 640, 480)[0]
              for h in (detected("Left", 1), detected("Right", 2))]
    assert calls[0] == (2, 96)
    assert [r.label for r in both] == [r.label for r in single]
    assert recognizer.recognize([], 640, 480) == [] and recognizer.last_timing is None


@pytest.mark.parametrize("top, label, status", [
    (0.80, "palm", "gesture"), (0.7999999999999999, "palm", "gesture"),
    (0.79, "palm", "uncertain"), (0.95, "no_gesture", "no_gesture"),
    (0.50, "no_gesture", "uncertain")])
def test_rejection_boundary(model, monkeypatch, top, label, status):
    recognizer = recognizer_of(model)
    row = np.full(3, (1 - top) / 2)
    row[CLASSES.index(label)] = top
    monkeypatch.setattr(recognizer, "predict_proba", lambda X: row[None])
    (result,) = recognizer.recognize([detected()], 640, 480)
    assert (result.status, result.label) == (status, label)
    assert ("Uncertain" in result.text()) == (status == "uncertain")


def test_invalid_hands_get_no_prediction(model):
    recognizer = recognizer_of(model)
    flat = hl.DetectedHand("Right", 0.9, np.zeros((21, 3), np.float32), None)
    broken = detected()
    broken.landmarks[3, 0] = np.nan
    unknown = detected("Both")
    results = recognizer.recognize([flat, detected(), broken, unknown], 640, 480)
    assert [r.status == "invalid" for r in results] == [True, False, True, True]
    assert all(r.label is None for r in results if r.status == "invalid")


class FakeLandmarker:
    def __init__(self, results):
        self.results = list(results)

    def detect_for_video(self, frame, timestamp_ms):
        result = self.results.pop(0)
        if isinstance(result, Exception):
            raise result
        return result


def pipeline_with(model, results, **keywords):
    return RecognitionPipeline(FakeLandmarker(results), recognizer_of(model),
                               HandPreviewSettings(warmup_frames=0), **keywords)


def test_states_follow_the_current_frame_only(model, monkeypatch):
    def forbidden(*_, **__):
        pytest.fail("nothing may be written to disk")

    monkeypatch.setattr(cv2, "imwrite", forbidden)
    monkeypatch.setattr(cv2, "VideoWriter", forbidden)
    two = [detected("Left", 1), detected("Right", 2)]
    pipeline = pipeline_with(model, [[detected()], two, [], [detected()],
                                     hl.HandLandmarkerError("boom")])
    counts = []
    for _ in range(5):
        frame = FRAME.copy()
        display = pipeline(frame, 30.0)
        counts.append(len(pipeline.results))
        assert display.shape == FRAME.shape and not frame.any()
    assert counts == [1, 2, 0, 1, 0]  # gone as soon as the hand or the detector fails
    stats = pipeline.statistics()
    assert stats["frames_by_hands_detected"] == {"0": 1, "1": 2, "2": 1}
    assert stats["stages"]["forest_ms"]["samples"] == 3
    assert stats["stages"]["drawing_ms"]["samples"] == 5


def test_classifier_failure_stops_instead_of_showing_old_results(model, monkeypatch):
    pipeline = pipeline_with(model, [[detected()], [detected()]])
    pipeline(FRAME.copy(), 30)

    def fail(*_):
        raise RuntimeError("model broke")

    monkeypatch.setattr(pipeline.recognizer, "recognize", fail)
    with pytest.raises(RuntimeError):
        pipeline(FRAME.copy(), 30)
    assert pipeline.results == []


def seen(label, status="gesture", side="Right"):
    return Recognition(status, label, 0.9, side, 0.9)


def test_trial_scoring():
    trial = guided.Trial("gesture", "t", "", ("fist",), "Right")
    frames = [[seen("fist")]] * 6 + [[seen("palm", side="Left")]] + [[seen("fist")]] + [
        [seen("fist", "uncertain")], []]
    score = guided.score_trial(trial, frames)
    assert score["verdict"] == "correct"
    assert score["outcomes"] == {"correct": 7, "incorrect": 1, "rejected": 1, "missed": 1}
    assert score["handedness"]["flips"] == 2
    assert score["handedness"]["label_changes_on_flip_frames"] == 2
    quiet = guided.Trial("quiet", "q", "")
    assert guided.score_trial(quiet, [[seen("no_gesture", "no_gesture")], []])["verdict"] == "passed"
    assert guided.score_trial(quiet, [[seen("like")]])["verdict"] == "false_command"
    two = guided.Trial("two", "w", "", ("fist", "palm"))
    assert guided.score_trial(two, [[seen("palm"), seen("fist")]])["verdict"] == "correct"
    assert guided.score_trial(two, [[seen("fist")]])["verdict"] == "missed"
    empty = guided.Trial("no_hand", "n", "")
    assert guided.score_trial(empty, [[], []])["verdict"] == "correct"


def test_plan_covers_every_gesture_with_both_hands():
    plan = guided.build_plan()
    gestures = [(t.expected[0], t.hand) for t in plan if t.kind == "gesture"]
    assert len(gestures) == 36 and len(set(gestures)) == 36
    assert {t.kind for t in plan} == {"gesture", "quiet", "no_hand", "two", "transition",
                                      "observe"}
    assert set(guided.HOW) == set(load_settings()["classes"]) - {"no_gesture"}
    assert len(guided.build_plan(("Right",), ["peace"])) == 1


def test_session_hides_answers_records_on_time_and_needs_confirmation(model):
    now = [0.0]
    saved = []
    session = guided.GuidedSession(guided.build_plan(("Right",), ["fist", "palm"]), {}, 3, 3,
                                   lambda results: saved.append(len(results)),
                                   clock=lambda: now[0])
    session.observe([seen("fist")])
    assert session.state == "ready" and not session.hides_predictions
    session.key(guided.SPACE)
    session.key(ord("y"))  # ignored before the recording has finished
    for time_s, label in ((1.0, "palm"), (3.0, "fist"), (4.0, "fist"), (6.1, "palm")):
        now[0] = time_s
        session.observe([seen(label)])
    assert session.state == "confirm" and not session.results
    session.key(ord("r"))
    assert session.state == "ready" and session.index == 0
    session.key(guided.SPACE)
    now[0] = 10
    session.observe([seen("fist")])
    now[0] = 14
    session.observe([])
    session.key(ord("y"))
    assert session.index == 1 and saved == [1, 2]
    summary = guided.summarize_trials(session.results)
    assert summary["redone"] == 1 and summary["trials_confirmed"] == 1
    assert summary["trial_level"] == {"gesture": {"correct": 1}}
    json.dumps(session.results)  # only plain numbers and labels are stored
    session.draw(FRAME.copy())
