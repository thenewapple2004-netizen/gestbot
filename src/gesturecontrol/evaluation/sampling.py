"""Reproducible stratified sampling of annotated hands for detection benchmarks."""

from __future__ import annotations

import numpy as np
import pandas as pd

from gesturecontrol.dataset.quality import SIZE_THRESHOLDS

SIZE_BANDS = ("<20", "20-<32", "32-<48", ">=48")


def size_band(shorter_side_px: float) -> str:
    return SIZE_BANDS[int(np.searchsorted(SIZE_THRESHOLDS, shorter_side_px, side="right"))]


def eligible_hands(manifest: pd.DataFrame) -> pd.DataFrame:
    """Rows with status "include", with size band and hands-per-image added."""
    per_image = manifest.groupby("image_id")["instance_id"].transform("size")
    hands = manifest.assign(hands_in_image=per_image)
    hands = hands[hands["status"] == "include"].sort_values("instance_id").reset_index(drop=True)
    hands["size_band"] = [size_band(v) for v in hands[["width_px", "height_px"]].min(axis=1)]
    return hands


def development_pool(hands: pd.DataFrame, fraction: float, seed: int) -> set[str]:
    """A fixed random share of split groups. Only these may be benchmarked."""
    groups = np.array(sorted(hands["split_group"].unique()))
    chosen = np.random.default_rng(seed).permutation(groups)[: max(1, round(fraction * len(groups)))]
    return set(chosen.tolist())


def allocate(available: pd.Series, total: int, minimum: int) -> dict[str, int]:
    """Split `total` over size bands: a floor per band, the rest by band size."""
    take = {band: min(minimum, int(n)) for band, n in available.items()}
    left = min(total, int(available.sum())) - sum(take.values())
    while left > 0:
        room = {b: int(available[b]) - take[b] for b in take if int(available[b]) > take[b]}
        # give the next hand to the band furthest below its proportional share
        band = max(sorted(room), key=lambda b: available[b] / (take[b] + 1))
        take[band] += 1
        left -= 1
    return take


def stratified_sample(
    hands: pd.DataFrame, seed_hands: int, minimum: int, pool: set[str], seed: int
) -> pd.DataFrame:
    """Pick seed hands (equal per label, spread over size bands), then keep every
    included hand of the chosen images so that matching is done per whole image."""
    inside = hands[hands["split_group"].isin(pool)]
    labels = sorted(inside["label"].unique())
    per_label = seed_hands // len(labels)
    rng = np.random.default_rng(seed + 1)
    chosen: list[str] = []
    for label in labels:
        cell = inside[inside["label"] == label]
        for band, count in allocate(cell["size_band"].value_counts().sort_index(), per_label, minimum).items():
            ids = np.sort(cell.loc[cell["size_band"] == band, "instance_id"].to_numpy())
            chosen.extend(rng.choice(ids, size=count, replace=False).tolist())
    images = set(hands.loc[hands["instance_id"].isin(chosen), "image_id"])
    sample = hands[hands["image_id"].isin(images)].copy()
    sample["is_seed"] = sample["instance_id"].isin(chosen)
    return sample.reset_index(drop=True)
