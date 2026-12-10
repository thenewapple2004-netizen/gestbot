"""Feature extraction pilot on previously benchmarked hands (sandboxed MediaPipe).

Writes private outputs to data/processed/ and artifacts/results/features/.
"""

from __future__ import annotations

import json
from datetime import date

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from gesturecontrol.evaluation import geometry
from gesturecontrol.features import normalization as nz
from gesturecontrol.features.synthetic import as_landmarks, hand, inverted
from gesturecontrol.vision.config import REPOSITORY, load_config
from gesturecontrol.vision.isolated_client import detect_isolated

DATASET = REPOSITORY / "data/raw/hagrid/hagrid-sample-30k-384p"
PROCESSED = REPOSITORY / "data/processed"
OUTPUT = REPOSITORY / "artifacts/results/features"
BENCHMARK = REPOSITORY / "artifacts/results/detection_benchmark/hand_results.csv"
PER_LABEL, SEED, VIDEO_IMAGES = 8, 20261211, 30


def select(manifest: pd.DataFrame) -> pd.DataFrame:
    """Per label, take hands from the benchmark, cycling through the size bands."""
    done = pd.read_csv(BENCHMARK)
    done = done[done["method"] == "full"][["instance_id", "label", "size_band", "split_group",
                                           "matched"]]
    reserved = set(json.loads((PROCESSED / "benchmark_groups.json").read_text()))
    included = set(manifest.loc[manifest["status"] == "include", "instance_id"])
    done = done[done["split_group"].astype(str).isin(reserved) & done["instance_id"].isin(included)]
    done = done.sort_values("instance_id").sample(frac=1, random_state=SEED)
    done["turn"] = done.groupby(["label", "size_band"]).cumcount()
    chosen = done.sort_values(["label", "turn", "size_band"]).groupby("label").head(PER_LABEL)
    return chosen.sort_values("instance_id").rename(columns={"matched": "benchmark_matched"})


def figures() -> None:
    """Synthetic shapes only: no dataset content."""
    edges = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10),
             (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (0, 17),
             (17, 18), (18, 19), (19, 20)]
    cases = [("near, 640x480", hand("peace") * 1.2, (640, 480), (0.3, 0.8), "#2a78d6"),
             ("far, 384x512", hand("peace") * 0.4, (384, 512), (0.7, 0.4), "#1baf7a"),
             ("inverted", inverted(hand("peace")), (640, 480), (0.6, 0.3), "#eda100")]
    figure, axes = plt.subplots(3, 2, figsize=(7, 9), dpi=130)
    for row, (name, points, (w, h), wrist, colour) in zip(axes, cases):
        landmarks = as_landmarks(points, w, h, wrist)
        shape, _ = nz.normalize(landmarks, w, h)
        for axis, data, limits, title in (
                (row[0], landmarks * (w, h, w), ((0, 640), (512, 0)), f"{name}: pixels"),
                (row[1], shape, ((-2.5, 2.5), (2.5, -2.5)), f"{name}: normalized")):
            for a, b in edges:
                axis.plot(data[[a, b], 0], data[[a, b], 1], color=colour, lw=2)
            axis.plot(*data[0, :2], "ko", ms=5)
            axis.set(xlim=limits[0], ylim=limits[1], aspect="equal")
            axis.set_title(title, fontsize=9, loc="left")
    figure.suptitle("Synthetic 'peace' hand (black dot = wrist)", fontsize=10)
    figure.tight_layout()
    figure.savefig(OUTPUT / "synthetic_normalization.png")


def spread(values) -> dict:
    return {"median": round(float(np.median(values)), 5),
            "p95": round(float(np.percentile(values, 95)), 5),
            "max": round(float(np.max(values)), 5)}


def main() -> None:
    manifest = pd.read_csv(PROCESSED / "hand_manifest.csv",
                           dtype={"split_group": str, "flags": str, "reasons": str})
    chosen = select(manifest)
    rules = json.loads((REPOSITORY / "configs/detection_benchmark.json").read_text())
    annotated = manifest[manifest["image_id"].isin(
        manifest.loc[manifest["instance_id"].isin(chosen["instance_id"]), "image_id"])]
    images = [group for _, group in annotated.groupby("image_id", sort=True)]
    data = [(DATASET / g["image_path"].iat[0]).read_bytes() for g in images]

    requests = [(d, {}) for d in data] + [(d, {"square": True}) for d in data]
    requests += [(d, {"video_repeat": 5}) for d in data[:VIDEO_IMAGES]]
    replies, _ = detect_isolated(requests)
    full, square = replies[:len(data)], replies[len(data):2 * len(data)]
    video = replies[2 * len(data):]

    def matched_hands(group, reply):
        """{instance_id: DetectedHand} using the approved one-to-one matching."""
        if "error" in reply:
            return {}
        width, height = reply["width"], reply["height"]
        size = np.array([group["image_width"].iat[0], group["image_height"].iat[0]])
        pad = (np.array([width, height]) - size) // 2  # zero unless square padded
        boxes = [[r.bbox_x * size[0], r.bbox_y * size[1], r.bbox_w * size[0], r.bbox_h * size[1]]
                 for r in group.itertuples()]
        points = [geometry.to_original(h.landmarks, (width, height), pad) for h in reply["hands"]]
        pairs = geometry.match(points, boxes, rules["match_min_iou"],
                               rules["match_min_containment"], rules["ambiguity_margin"])[0]
        return {group["instance_id"].iat[b]: reply["hands"][d] for b, d in pairs.items()}

    wanted = set(chosen["instance_id"])
    records, vectors, raw, world = [], [], [], []
    square_diff, video_diff, invariance, ratios = [], [], [], {}
    uncorrected, parts, scale_change = [], {}, {"mean_of_4_knuckles": [], "middle_mcp": [], "max_distance": []}
    info = chosen.set_index("instance_id")
    for number, (group, reply) in enumerate(zip(images, full)):
        found = matched_hands(group, reply)
        padded = matched_hands(group, square[number])
        tracked = matched_hands(group, video[number]) if number < len(video) else {}
        for instance in sorted(wanted & set(group["instance_id"])):
            row = info.loc[instance]
            record = {"instance_id": instance, "label": row["label"], "size_band": row["size_band"],
                      "hands_in_image": len(group), "split_group": row["split_group"],
                      "benchmark_matched": bool(row["benchmark_matched"]), "status": "ok",
                      "reason": ""}
            records.append(record)
            if instance not in found:
                record.update(status="not_detected", reason=reply.get("error", "no matched hand"))
                continue
            detected = found[instance]
            width, height = reply["width"], reply["height"]
            try:
                features = nz.hand_features(detected, width, height)
            except nz.InvalidLandmarksError as error:
                record.update(status="invalid", reason=str(error))
                continue
            record.update(handedness=features.handedness, score=features.handedness_score,
                          palm_px=features.palm_size_px, width=width, height=height)
            vectors.append(features.values)
            raw.append(detected.landmarks)
            world.append(detected.world_landmarks)

            # Checks on real landmarks.
            moved = detected.landmarks * 0.5 + (0.2, 0.1, 0.03)
            invariance.append(np.abs(nz.feature_vector(moved, width, height)
                                     - features.values).max())
            pixels = nz.to_pixel_space(detected.landmarks, width, height)
            palm = nz.palm_size(pixels)
            distances = np.linalg.norm(pixels - pixels[0], axis=1)
            ratios.setdefault(row["label"], []).append(
                (distances.max() / palm, distances[9] / palm))
            flat = detected.landmarks - detected.landmarks[0]  # no aspect correction
            flat = flat / np.linalg.norm(flat[list(nz.KNUCKLES)], axis=1).mean()
            uncorrected.append(np.abs(flat.reshape(63) - features.values).max())
            if tracked.get(instance) is not None:
                reply_v = video[number]
                other = nz.feature_vector(tracked[instance].landmarks, reply_v["width"], reply_v["height"])
                delta = np.abs(other - features.values).reshape(21, 3)
                parts.setdefault("xy", []).append(float(delta[:, :2].mean()))
                parts.setdefault("z", []).append(float(delta[:, 2].mean()))
                after = nz.to_pixel_space(tracked[instance].landmarks, reply_v["width"], reply_v["height"])
                for name, measure in (("mean_of_4_knuckles", nz.palm_size),
                                      ("middle_mcp", lambda p: np.linalg.norm(p[9] - p[0])),
                                      ("max_distance", lambda p: np.linalg.norm(p - p[0], axis=1).max())):
                    scale_change[name].append(float(100 * abs(measure(after) / measure(pixels) - 1)))
            for other, size, store in ((padded.get(instance), square[number], square_diff),
                                       (tracked.get(instance),
                                        video[number] if number < len(video) else None, video_diff)):
                if other is not None:
                    again = nz.feature_vector(other.landmarks, size["width"], size["height"])
                    store.append(np.abs(again - features.values).max())

    meta = pd.DataFrame(records)
    X = np.stack(vectors).astype(np.float32)
    ok = meta[meta["status"] == "ok"]
    shaped = X.reshape(-1, 21, 3)
    candidates = {label: np.median(v, axis=0) for label, v in ratios.items()}
    longest = {k: round(float(v[0]), 2) for k, v in candidates.items()}
    middle = {k: round(float(v[1]), 2) for k, v in candidates.items()}
    # Which side is the index finger on? (+ means towards image right of the pinky)
    side = np.where(shaped[:, 5, 0] > shaped[:, 17, 0], "index_right", "index_left")
    pairs = ok.assign(side=side)
    pairs = pairs[pairs["label"].str.replace("_inverted", "").isin(["stop", "peace", "two_up"])]
    summary = {
        "index_side_by_label_and_hand": {
            f"{label} / {hand_} hand": counts.value_counts().to_dict()
            for (label, hand_), counts in pairs.groupby(["label", "handedness"])["side"]},
        "video_vs_image_mean_abs_diff": {k: spread(v) for k, v in parts.items()},
        "scale_candidate_change_video_vs_image_pct": {k: spread(v) for k, v in scale_change.items()},
        "date": date.today().isoformat(), "schema_version": nz.SCHEMA_VERSION,
        "inference": "sandboxed (no network)",
        "selected_hands": len(meta), "images": len(images),
        "status": meta["status"].value_counts().to_dict(),
        "agrees_with_benchmark": int(((meta["status"] == "ok") == meta["benchmark_matched"]).sum()),
        "by_label": meta.groupby("label")["status"].apply(
            lambda s: f"{(s == 'ok').sum()}/{len(s)}").to_dict(),
        "selected_by_size": meta["size_band"].value_counts().to_dict(),
        "handedness": ok["handedness"].value_counts().to_dict(),
        "ok_in_multi_hand_images": int((ok["hands_in_image"] > 1).sum()),
        "feature_shape": list(X.shape), "dtype": str(X.dtype),
        "all_finite": bool(np.isfinite(X).all()),
        "max_abs_wrist": float(np.abs(shaped[:, 0]).max()),
        "palm_size_after_range": [
            round(float(f([nz.palm_size(s) for s in shaped])), 6) for f in (min, max)],
        "value_range": [round(float(X.min()), 3), round(float(X.max()), 3)],
        "max_change_after_shift_and_scale": float(np.max(invariance)),
        "square_vs_original_max_feature_diff": {"hands": len(square_diff), **spread(square_diff)},
        "video_vs_image_max_feature_diff": {"hands": len(video_diff), **spread(video_diff)},
        "without_aspect_correction_max_feature_diff": spread(uncorrected),
        "max_distance_over_palm_by_label": longest,
        "wrist_to_middle_mcp_over_palm_by_label": middle,
        "median_middle_mcp_y_by_label": {
            label: round(float(np.median(shaped[(ok["label"] == label).to_numpy(), 9, 1])), 2)
            for label in sorted(ok["label"].unique())},
    }

    OUTPUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        PROCESSED / "pilot_features.npz", features=X, feature_names=np.array(nz.FEATURE_NAMES),
        schema_version=nz.SCHEMA_VERSION,
        schema=json.dumps(nz.feature_metadata(*load_config())), instance_id=ok["instance_id"].to_numpy(str),
        landmarks=np.stack(raw), world_landmarks=np.stack(world))
    with np.load(PROCESSED / "pilot_features.npz") as saved:  # read back and validate
        nz.check_compatible(json.loads(str(saved["schema"])), nz.feature_metadata(*load_config()))
        nz.validate_features(saved["features"])
    meta.to_csv(PROCESSED / "pilot_metadata.csv", index=False)
    (OUTPUT / "pilot_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    figures()
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
