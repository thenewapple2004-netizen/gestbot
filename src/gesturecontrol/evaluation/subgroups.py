"""Subgroup tables for one evaluated partition (never the test set)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from gesturecontrol.dataset import splits
from gesturecontrol.evaluation import classification as cl
from gesturecontrol.evaluation.sampling import size_band

FLAGS = ("small_hand", "extremely_small", "narrow_box", "possibly_clipped", "dark_image",
         "overlapping_box", "elongated_box", "similar_to_other_image", "short_box")

def hand_details(accounting: pd.DataFrame, features: Path) -> pd.DataFrame:
    """Ledger facts for these hands only (size, flags, handedness)."""
    ids = set(accounting["instance_id"])
    ledger = splits.read_csv_rows(features / "ledger.csv", ids, [
        "instance_id", "status", "handedness", "handedness_score", "width_px", "height_px",
        "flags", "image_id"])
    if len(ledger) != len(ids):
        raise splits.SplitError("The ledger does not cover the validation hands")
    per_image = ledger.groupby("image_id")["instance_id"].transform("size")
    shorter = ledger[["width_px", "height_px"]].astype(float).min(axis=1)
    return ledger.assign(size_band=shorter.map(size_band),
                         image_hands=np.where(per_image > 1, "multiple", "single"))


def subgroups(y, predicted, details: pd.DataFrame) -> pd.DataFrame:
    """details is in the same row order as y."""
    score = details["handedness_score"].astype(float)
    tables = [
        cl.subgroup(y, predicted, "hand_size_px", details["size_band"].to_numpy(str)),
        cl.subgroup(y, predicted, "predicted_handedness", details["handedness"].to_numpy(str)),
        cl.subgroup(y, predicted, "hands_in_image", details["image_hands"].to_numpy(str)),
        cl.subgroup(y, predicted, "handedness_score", np.select(
            [score < 0.8, score < 0.95], ["<0.80", "0.80-<0.95"], ">=0.95")),
    ]
    flags = details["flags"].fillna("")
    for name in FLAGS:
        has = flags.str.split(";").map(lambda values: name in values).to_numpy()
        if has.any():
            tables.append(cl.subgroup(y[has], predicted[has], "quality_flag",
                                      np.full(has.sum(), name)))
    none = (flags == "").to_numpy()
    if none.any():
        tables.append(cl.subgroup(y[none], predicted[none], "quality_flag",
                                  np.full(none.sum(), "unflagged")))
    return pd.concat(tables, ignore_index=True)
