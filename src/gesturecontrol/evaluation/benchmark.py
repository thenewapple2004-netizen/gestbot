"""Run several input-preparation methods through one detector and score them."""

from __future__ import annotations

import time
from collections.abc import Callable

import numpy as np
import pandas as pd

from gesturecontrol.evaluation import geometry
from gesturecontrol.vision.pipeline import summarize

FULL_METHODS = ("full", "full_square")


def method_names(paddings: dict[str, float]) -> list[str]:
    return list(FULL_METHODS) + [n + s for n in paddings for s in ("", "_square")]


def _run_one(detector, image, origin, square, clock):
    """Prepare one input, detect, and return landmarks in original pixels."""
    start = clock()
    pad = (0, 0)
    if square:
        image, pad = geometry.square_pad(image)
    ready = clock()
    hands = detector.detect(image)
    end = clock()
    size = (image.shape[1], image.shape[0])
    points = [geometry.to_original(h.landmarks, size, pad, origin) for h in hands]
    # A sandboxed detector reports its own time, which excludes the pipe.
    inner = getattr(detector, "last_inference_ms", None)
    return points, (end - ready) * 1000 if inner is None else inner, (end - start) * 1000


def benchmark_image(detector, image, hands: pd.DataFrame, settings: dict,
                    clock: Callable[[], float] = time.perf_counter):
    """All methods on one image. `hands` are the annotated hands of that image.

    Returns (hand rows, call rows, {(instance_id, method): landmarks}).
    """
    height, width = image.shape[:2]
    boxes = [[r.bbox_x * width, r.bbox_y * height, r.bbox_w * width, r.bbox_h * height]
             for r in hands.itertuples()]
    ids = hands["instance_id"].tolist()
    limits = (settings["match_min_iou"], settings["match_min_containment"],
              settings["ambiguity_margin"])
    hand_rows, call_rows, found = [], [], {}

    def score(method, points, inference_ms, total_ms, targets, error=""):
        pairs, ambiguous, unmatched, scores = geometry.match(points, boxes, *limits)
        call_rows.append({
            "image_id": hands["image_id"].iat[0], "method": method, "inference_ms": inference_ms,
            "total_ms": total_ms, "detections": len(points), "unmatched": len(unmatched),
            "ambiguous": len(ambiguous), "error": error,
        })
        for b in targets:
            near = [d for d in range(len(points)) if scores[b, d][0] > 0]
            if error:
                outcome = "error"
            elif b in pairs:
                outcome = "matched"
            elif any(d in ambiguous for d in near):
                outcome = "ambiguous"
            elif not points:
                outcome = "no_detection"
            elif any(other != b and d in pairs.values() for other, d in pairs.items()) and not near:
                outcome = "other_hand_only"
            else:
                outcome = "poor_overlap"
            best = max((scores[b, d] for d in range(len(points))), default=(0.0, 0.0))
            used = scores[b, pairs[b]] if b in pairs else best
            hand_rows.append({"instance_id": ids[b], "method": method, "outcome": outcome,
                              "matched": outcome == "matched", "iou": used[0],
                              "containment": used[1]})
            if b in pairs:
                found[ids[b], method] = points[pairs[b]]

    def attempt(method, source, origin, targets):
        try:
            points, inference_ms, total_ms = _run_one(
                detector, source, origin, method.endswith("_square"), clock)
        except Exception as error:  # recorded, never dropped silently
            score(method, [], np.nan, np.nan, targets, f"{type(error).__name__}: {error}")
        else:
            score(method, points, inference_ms, total_ms, targets)

    for method in FULL_METHODS:
        attempt(method, image, (0, 0), range(len(boxes)))
    for name, padding in settings["crop_paddings"].items():
        for target, box in enumerate(boxes):
            x0, y0, x1, y1 = geometry.crop_region(box, padding, width, height)
            for method in (name, name + "_square"):
                attempt(method, image[y0:y1, x0:x1], (x0, y0), [target])
    return hand_rows, call_rows, found


# ------------------------------------------------------------------ summaries
def rates(rows: pd.DataFrame, by: str) -> dict:
    """{group: {method: {matched, total, rate}}}"""
    table = rows.groupby([by, "method"], observed=True)["matched"].agg(["sum", "size"])
    out: dict = {}
    for (group, method), values in table.iterrows():
        out.setdefault(str(group), {})[method] = {
            "matched": int(values["sum"]), "total": int(values["size"]),
            "rate": round(float(values["sum"] / values["size"]), 4),
        }
    return out


def weighted_rate(rows: pd.DataFrame, population: pd.DataFrame) -> float:
    """Reweight the stratified sample to the label x size mix of all included hands."""
    cells = ["label", "size_band"]
    rate = rows.groupby(cells)["matched"].mean()
    share = population.groupby(cells).size()
    share = share[share.index.isin(rate.index)]
    return float((rate.loc[share.index] * share).sum() / share.sum())


def group_bootstrap(rows: pd.DataFrame, samples: int, seed: int) -> list[float]:
    """95% interval of the success rate, resampling whole split groups."""
    totals = rows.groupby("split_group")["matched"].agg(["sum", "size"]).to_numpy()
    picks = np.random.default_rng(seed).integers(0, len(totals), (samples, len(totals)))
    drawn = totals[picks].sum(axis=1)
    return [round(float(v), 4) for v in np.percentile(drawn[:, 0] / drawn[:, 1], [2.5, 97.5])]


def summarise_methods(hand_rows, call_rows, population, settings) -> dict:
    out = {}
    for method, rows in hand_rows.groupby("method", sort=False):
        calls = call_rows[call_rows["method"] == method]
        timed = calls[calls["error"] == ""]
        out[method] = {
            "hands_evaluated": len(rows),
            "matched": int(rows["matched"].sum()),
            "success_rate": round(float(rows["matched"].mean()), 4),
            "success_rate_95ci": group_bootstrap(rows, settings["bootstrap_samples"], settings["seed"]),
            "success_rate_reweighted": round(weighted_rate(rows, population), 4),
            "outcomes": {k: int(v) for k, v in rows["outcome"].value_counts().items()},
            "missed": int((~rows["matched"]).sum()),
            "detector_calls": len(calls),
            "detections": int(calls["detections"].sum()),
            "unmatched_detections": int(calls["unmatched"].sum()),
            "ambiguous_detections": int(calls["ambiguous"].sum()),
            "errors": int((calls["error"] != "").sum()),
            "inference": summarize(timed["inference_ms"].tolist()),
            "total_processing_s": round(float(timed["total_ms"].sum()) / 1000, 1),
        }
    return out


def paired(hand_rows: pd.DataFrame, base: str, other: str) -> dict:
    """Same hands under two methods."""
    wide = hand_rows.pivot(index="instance_id", columns="method", values="matched")
    a, b = wide[base].astype(bool), wide[other].astype(bool)
    return {"both": int((a & b).sum()), f"only_{base}": int((a & ~b).sum()),
            f"only_{other}": int((~a & b).sum()), "neither": int((~a & ~b).sum()),
            "either_rate": round(float((a | b).mean()), 4)}


def landmark_shift(found: dict, hands: pd.DataFrame, a: str, b: str) -> dict:
    """Difference (not error: there is no ground truth) between two methods."""
    pixels, relative = [], []
    for row in hands.itertuples():
        first, second = found.get((row.instance_id, a)), found.get((row.instance_id, b))
        if first is not None and second is not None:
            shift = float(np.linalg.norm(first - second, axis=1).mean())
            pixels.append(shift)
            relative.append(100 * shift / max(row.width_px, row.height_px))
    if not pixels:
        return {"hands": 0}
    return {"hands": len(pixels), "median_px": round(float(np.median(pixels)), 2),
            "p95_px": round(float(np.percentile(pixels, 95)), 2),
            "max_px": round(float(np.max(pixels)), 2),
            "median_pct_of_hand": round(float(np.median(relative)), 2),
            "p95_pct_of_hand": round(float(np.percentile(relative, 95)), 2)}
