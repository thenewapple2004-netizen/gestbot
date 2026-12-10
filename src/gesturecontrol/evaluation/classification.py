"""Metrics for the gesture classifier. Pure calculations on labels and probabilities."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn import metrics

NO_GESTURE = "no_gesture"


def confusion(y: np.ndarray, predicted: np.ndarray, classes: list[str]) -> pd.DataFrame:
    """Rows are the true label, columns the prediction, both in the order of classes."""
    matrix = metrics.confusion_matrix(y, predicted, labels=classes)
    return pd.DataFrame(matrix, index=pd.Index(classes, name="true"),
                        columns=pd.Index(classes, name="predicted"))


def row_normalized(matrix: pd.DataFrame) -> pd.DataFrame:
    return matrix.div(matrix.sum(axis=1).replace(0, np.nan), axis=0).fillna(0)


def per_class(y: np.ndarray, predicted: np.ndarray, classes: list[str]) -> pd.DataFrame:
    precision, recall, f1, support = metrics.precision_recall_fscore_support(
        y, predicted, labels=classes, zero_division=0)
    matrix = confusion(y, predicted, classes).to_numpy()
    true_positive = np.diag(matrix)
    return pd.DataFrame({
        "true_positive": true_positive,
        "false_positive": matrix.sum(axis=0) - true_positive,
        "false_negative": matrix.sum(axis=1) - true_positive,
        "precision": precision, "recall": recall, "f1": f1, "support": support,
    }, index=pd.Index(classes, name="label"))


def overall(y: np.ndarray, probabilities: np.ndarray, classes: list[str]) -> dict:
    """classes must be the column order of probabilities."""
    names = np.asarray(classes)
    predicted = names[probabilities.argmax(axis=1)]
    if list(names) != sorted(classes) or not set(y) <= set(classes):
        raise ValueError("classes must be sorted and contain every true label")
    column = np.searchsorted(names, y)
    true_probability = probabilities[np.arange(len(y)), column]
    result = {
        "samples": len(y), "correct": int((predicted == y).sum()),
        "incorrect": int((predicted != y).sum()),
        "accuracy": metrics.accuracy_score(y, predicted),
        "balanced_accuracy": metrics.balanced_accuracy_score(y, predicted),
        "log_loss": metrics.log_loss(y, probabilities, labels=classes),
        "samples_with_zero_probability_for_true_label": int((true_probability == 0).sum()),
    }
    for average in ("macro", "weighted"):
        precision, recall, f1, _ = metrics.precision_recall_fscore_support(
            y, predicted, labels=classes, average=average, zero_division=0)
        result.update({f"{average}_precision": precision, f"{average}_recall": recall,
                       f"{average}_f1": f1})
    for k in (2, 3):
        if len(classes) > k:
            result[f"top_{k}_accuracy"] = metrics.top_k_accuracy_score(
                y, probabilities, k=k, labels=classes)
    return {key: float(v) if isinstance(v, (np.floating, float)) else v
            for key, v in result.items()}


def error_pairs(matrix: pd.DataFrame, top: int = 15) -> pd.DataFrame:
    """The most frequent (true, predicted) mistakes."""
    long = matrix.stack().rename("count").reset_index()
    long = long[(long["true"] != long["predicted"]) & (long["count"] > 0)].copy()
    long["share_of_true"] = long["count"] / matrix.sum(axis=1).loc[long["true"]].to_numpy()
    return long.sort_values(["count", "true", "predicted"],
                            ascending=[False, True, True]).head(top).reset_index(drop=True)


def pair_counts(matrix: pd.DataFrame, pairs: list[tuple[str, str]]) -> pd.DataFrame:
    """Confusions in both directions for chosen pairs that exist in the matrix."""
    totals = matrix.sum(axis=1)
    return pd.DataFrame([{
        "a": a, "b": b, "a_as_b": int(matrix.loc[a, b]), "a_total": int(totals[a]),
        "b_as_a": int(matrix.loc[b, a]), "b_total": int(totals[b]),
    } for a, b in pairs if a in matrix.index and b in matrix.index])


def no_gesture_report(matrix: pd.DataFrame) -> dict:
    """Confusions between "a hand that makes no command" and intentional gestures."""
    row, column = matrix.loc[NO_GESTURE], matrix[NO_GESTURE]
    as_gesture = row.drop(NO_GESTURE)
    from_gesture = column.drop(NO_GESTURE)
    gestures = int(matrix.drop(index=NO_GESTURE).to_numpy().sum())
    predicted_gestures = int(matrix.drop(columns=NO_GESTURE).to_numpy().sum())
    return {
        "no_gesture_samples": int(row.sum()),
        "classified_as_a_gesture": int(as_gesture.sum()),
        "false_activation_rate": float(as_gesture.sum() / row.sum()),
        "intentional_samples": gestures,
        "intentional_classified_as_no_gesture": int(from_gesture.sum()),
        "missed_command_share": float(from_gesture.sum() / gestures),
        "share_of_gesture_predictions_that_were_no_gesture":
            float(as_gesture.sum() / predicted_gestures),
        "most_predicted_for_no_gesture": {
            k: int(v) for k, v in as_gesture.sort_values(ascending=False).head(6).items()},
        "gestures_most_often_called_no_gesture": {
            k: int(v) for k, v in from_gesture.sort_values(ascending=False).head(6).items()},
    }


def detection_aware(accounting: pd.DataFrame, correct_ids: set[str]) -> tuple[dict, pd.DataFrame]:
    """Recognition over every annotated hand; a missed detection counts as a failure."""
    hands = accounting.assign(extracted=accounting["status"] == "ok",
                              correct=accounting["instance_id"].isin(correct_ids))
    if (hands["correct"] & ~hands["extracted"]).any():
        raise ValueError("A hand without features cannot be classified correctly")
    table = hands.groupby("label").agg(annotated=("correct", "size"),
                                       extracted=("extracted", "sum"), correct=("correct", "sum"))
    table["detection_success"] = table["extracted"] / table["annotated"]
    table["classification_recall"] = table["correct"] / table["extracted"].replace(0, np.nan)
    table["detection_aware_recall"] = table["correct"] / table["annotated"]
    total = table[["annotated", "extracted", "correct"]].sum()
    summary = {
        "annotated_hands": int(total["annotated"]), "extracted": int(total["extracted"]),
        "correct": int(total["correct"]),
        "detection_success": float(total["extracted"] / total["annotated"]),
        "accuracy_on_extracted": float(total["correct"] / total["extracted"]),
        "detection_aware_accuracy": float(total["correct"] / total["annotated"]),
        "macro_detection_aware_recall": float(table["detection_aware_recall"].mean()),
    }
    return summary, table


def _resampled(y, predicted, groups, classes, resamples: int, seed: int):
    """Accuracy and macro F1 of each resample of whole split groups."""
    names, group = np.unique(groups, return_inverse=True)
    index = {c: i for i, c in enumerate(classes)}
    size = len(classes)
    per_group = np.zeros((len(names), size * size))
    cells = np.array([index[a] * size + index[b] for a, b in zip(y, predicted)])
    np.add.at(per_group, (group, cells), 1)
    rng = np.random.default_rng(seed)
    weights = rng.multinomial(len(names), np.full(len(names), 1 / len(names)), size=resamples)
    matrices = (weights @ per_group).reshape(resamples, size, size)
    hits = np.diagonal(matrices, axis1=1, axis2=2)
    accuracy = hits.sum(axis=1) / matrices.sum(axis=(1, 2))
    denominator = matrices.sum(axis=1) + matrices.sum(axis=2)
    f1 = np.divide(2 * hits, denominator, out=np.zeros_like(hits), where=denominator > 0)
    return len(names), accuracy, f1.mean(axis=1)


def _interval(values) -> list[float]:
    return [float(v) for v in np.percentile(values, [2.5, 97.5])]


def group_bootstrap(y: np.ndarray, predicted: np.ndarray, groups: np.ndarray,
                    classes: list[str], resamples: int = 2000, seed: int = 42) -> dict:
    """95% intervals from resampling whole split groups with replacement."""
    count, accuracy, macro_f1 = _resampled(y, predicted, groups, classes, resamples, seed)
    return {"groups": count, "resamples": resamples, "seed": seed,
            "accuracy_95": _interval(accuracy), "macro_f1_95": _interval(macro_f1)}


def paired_bootstrap(y, baseline, candidate, groups, classes, resamples: int = 2000,
                     seed: int = 42) -> dict:
    """95% intervals of candidate minus baseline on the same resampled groups."""
    _, accuracy_a, f1_a = _resampled(y, baseline, groups, classes, resamples, seed)
    _, accuracy_b, f1_b = _resampled(y, candidate, groups, classes, resamples, seed)
    return {"accuracy_difference_95": _interval(accuracy_b - accuracy_a),
            "macro_f1_difference_95": _interval(f1_b - f1_a)}


def rejection_table(y: np.ndarray, probabilities: np.ndarray, classes: list[str],
                    thresholds: list[float]) -> pd.DataFrame:
    """Effect of ignoring predictions whose highest probability is below a threshold."""
    predicted = np.asarray(classes)[probabilities.argmax(axis=1)]
    top = probabilities.max(axis=1)
    correct, gesture = predicted == y, y != NO_GESTURE
    rows = []
    for threshold in thresholds:
        accepted = top >= threshold - 1e-12
        command = accepted & (predicted != NO_GESTURE)
        rows.append({
            "threshold": threshold, "coverage": float(accepted.mean()),
            "accepted": int(accepted.sum()),
            "accepted_accuracy": float(correct[accepted].mean()) if accepted.any() else np.nan,
            "rejected_correct": int((~accepted & correct).sum()),
            "rejected_incorrect": int((~accepted & ~correct).sum()),
            "false_commands_from_no_gesture": int((command & ~gesture).sum()),
            "wrong_gesture_commands": int((command & gesture & ~correct).sum()),
            "correct_gesture_acceptance": float((accepted & correct)[gesture].mean()),
        })
    return pd.DataFrame(rows)


def subgroup(y: np.ndarray, predicted: np.ndarray, by: str, values: np.ndarray,
             small: int = 100) -> pd.DataFrame:
    """Accuracy per subgroup, with the class mix that can explain a difference."""
    rows = []
    for value in sorted(set(values)):
        chosen = values == value
        truth, guess = y[chosen], predicted[chosen]
        gesture = truth != NO_GESTURE
        rows.append({
            "by": by, "value": value, "samples": int(chosen.sum()),
            "gesture_samples": int(gesture.sum()),
            "gesture_correct": int((truth[gesture] == guess[gesture]).sum()),
            "accuracy": float((truth == guess).mean()),
            "gesture_accuracy": float((truth[gesture] == guess[gesture]).mean())
            if gesture.any() else np.nan,
            "no_gesture_share": float((~gesture).mean()),
            "no_gesture_recall": float((guess[~gesture] == NO_GESTURE).mean())
            if (~gesture).any() else np.nan,
            "small_group": bool(chosen.sum() < small),
        })
    return pd.DataFrame(rows)
