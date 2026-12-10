"""Dataset figures built from the cleaned hand manifest.

Numbers are computed first (chart_data), checked against the quality report
(reconcile), and only then drawn. Participant identifiers are used for counting
and are never written into a figure or a statistics file.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")  # draw to files only, no windows

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

DPI = 300
SEED = 42
NO_GESTURE = "no_gesture"
THRESHOLDS_PX = (20, 32, 48)
# Blue = target gestures, orange = no_gesture, in every figure.
BLUE, ORANGE = "#257de0", "#f47230"
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
SIZE_COLUMNS = {"width_px": "Box width", "height_px": "Box height", "min_side_px": "Shorter side"}

STYLE = {
    "figure.facecolor": "white",
    "font.size": 9,
    "text.color": INK,
    "axes.titlesize": 10,
    "axes.titlelocation": "left",
    "axes.labelcolor": INK,
    "axes.edgecolor": MUTED,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "axes.axisbelow": True,
    "pdf.fonttype": 42,
}


# ------------------------------------------------------------------- numbers
def load_manifest(path: Path) -> pd.DataFrame:
    manifest = pd.read_csv(path, dtype={"reasons": str, "flags": str, "split_group": str})
    manifest["min_side_px"] = manifest[["width_px", "height_px"]].min(axis=1)
    return manifest


def outlier_summary(values: pd.Series) -> dict:
    """Quartiles and the usual 1.5 x IQR fences."""
    q1, median, q3 = values.quantile([0.25, 0.5, 0.75])
    low, high = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
    return {
        "count": int(values.size),
        "min": float(values.min()),
        "q1": float(q1),
        "median": float(median),
        "mean": float(values.mean()),
        "q3": float(q3),
        "max": float(values.max()),
        "upper_fence": float(high),
        "outliers_below": int((values < low).sum()),
        "outliers_above": int((values > high).sum()),
    }


def chart_data(manifest: pd.DataFrame) -> dict:
    """Every number that appears in the aggregate figures."""
    kept = manifest[manifest["status"] == "include"]
    images = kept.drop_duplicates("image_id")
    labels = kept["label"].value_counts()
    targets = labels.drop(NO_GESTURE, errors="ignore")
    per_image = kept.groupby("image_id").size()
    per_person = images.groupby("participant_id").size()
    per_class = images.groupby("folder_gesture")["participant_id"].nunique()
    flag_lists = kept["flags"].fillna("").map(lambda text: [f for f in text.split(";") if f])
    flags = flag_lists.explode().value_counts()
    flags_per_hand = flag_lists.map(len).value_counts().sort_index()

    def totals(frame):
        return {
            "images": int(frame["image_id"].nunique()),
            "hand_instances": len(frame),
            "target_instances": int((frame["label"] != NO_GESTURE).sum()),
            "no_gesture_instances": int((frame["label"] == NO_GESTURE).sum()),
            "participants": int(frame["participant_id"].nunique()),
            "split_groups": int(frame["split_group"].nunique()),
        }

    return {
        "before": totals(manifest),
        "after": totals(kept),
        "hand_status": {s: int((manifest["status"] == s).sum())
                        for s in ("include", "review", "exclude")},
        "target_counts": {k: int(v) for k, v in targets.sort_values(ascending=False).items()},
        "no_gesture_count": int(labels.get(NO_GESTURE, 0)),
        "imbalance_ratio": float(targets.max() / targets.min()),
        "single_hand_images": int((per_image == 1).sum()),
        "multiple_hand_images": int((per_image > 1).sum()),
        "sizes": {column: outlier_summary(kept[column]) for column in SIZE_COLUMNS},
        "below_threshold": {
            column: {str(t): int((kept[column] < t).sum()) for t in THRESHOLDS_PX}
            for column in SIZE_COLUMNS
        },
        "median_shorter_side_by_label": {
            k: float(v) for k, v in kept.groupby("label")["min_side_px"].median().sort_values().items()
        },
        "below_32px_pct_by_label": {
            k: float(v) for k, v in
            (kept["min_side_px"] < 32).groupby(kept["label"]).mean().mul(100).sort_values().items()
        },
        "width_height": {
            "correlation": float(kept["width_px"].corr(kept["height_px"])),
            "taller_than_wide_pct": float(100 * (kept["height_px"] > kept["width_px"]).mean()),
        },
        "images_per_participant": outlier_summary(per_person),
        "images_per_participant_counts": {
            int(k): int(v) for k, v in per_person.value_counts().sort_index().items()
        },
        "participants_per_class": {k: int(v) for k, v in per_class.sort_values().items()},
        "flag_counts": {k: int(v) for k, v in flags.items()},
        "hands_by_number_of_flags": {int(k): int(v) for k, v in flags_per_hand.items()},
    }


def reconcile(data: dict, quality_summary: dict) -> dict[str, bool]:
    """Compare the chart numbers with the saved quality report."""
    cleaning = quality_summary["cleaning_summary"]
    classes = cleaning["class_distribution"]
    report_after = {k: int(v["after"]) for k, v in classes.items()}
    return {
        "before_totals": data["before"] == cleaning["before"],
        "after_totals": data["after"] == cleaning["after"],
        "hand_status": data["hand_status"] == cleaning["hand_status"],
        "class_counts": {**data["target_counts"], NO_GESTURE: data["no_gesture_count"]} == report_after,
        "images_by_hand_count": data["single_hand_images"] + data["multiple_hand_images"]
        == data["after"]["images"],
        "participant_histogram": sum(k * v for k, v in data["images_per_participant_counts"].items())
        == data["after"]["images"],
        "flag_breakdown": sum(data["hands_by_number_of_flags"].values())
        == data["after"]["hand_instances"],
    }


def select_samples(manifest: pd.DataFrame, seed: int = SEED) -> tuple[list[str], str]:
    """Pick one image per gesture folder, and one with a gesture plus no_gesture."""
    kept = manifest[manifest["status"] == "include"]
    rng = np.random.default_rng(seed)
    chosen = []
    for gesture in sorted(kept["folder_gesture"].unique()):
        ids = kept.loc[(kept["folder_gesture"] == gesture) & (kept["label"] == gesture), "image_id"]
        chosen.append(str(rng.choice(sorted(ids.unique()))))
    mixed = kept.groupby("image_id")["label"].agg(
        lambda labels: NO_GESTURE in set(labels) and len(set(labels)) > 1
    )
    return chosen, str(rng.choice(sorted(mixed[mixed].index)))


# ------------------------------------------------------------------- figures
def _save(figure, folder: Path, name: str, pdf: bool = True) -> list[Path]:
    folder.mkdir(parents=True, exist_ok=True)
    paths = [folder / f"{name}.png"] + ([folder / f"{name}.pdf"] if pdf else [])
    for path in paths:
        figure.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(figure)  # free the memory
    return paths


def _bars(ax, names, values, colors, value_format="{:,}"):
    """Horizontal bars from zero, first item on top, with the count on each."""
    bars = ax.barh(list(names), list(values), color=colors, height=0.72)
    ax.bar_label(bars, labels=[value_format.format(v) for v in values], padding=3, fontsize=8)
    ax.invert_yaxis()
    ax.margins(x=0.09)
    ax.tick_params(axis="y", length=0, labelcolor=INK)
    ax.xaxis.grid(True)


def _threshold_lines(ax, vertical=True, labels=True):
    for threshold in THRESHOLDS_PX:
        (ax.axvline if vertical else ax.axhline)(threshold, color=INK, linewidth=0.7, linestyle="--")
        if labels and vertical:
            ax.annotate(f"{threshold}", (threshold, 1.0), xycoords=("data", "axes fraction"),
                        ha="center", va="bottom", fontsize=7, color=MUTED)


def _table(ax, rows, columns, widths):
    ax.axis("off")
    table = ax.table(cellText=rows, colLabels=columns, colWidths=widths, loc="center",
                     cellLoc="right")
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 1.5)
    for (row, column), cell in table.get_celld().items():
        cell.set_edgecolor(GRID)
        cell.visible_edges = "B"
        if column == 0:
            cell.set_text_props(ha="left")
        if row == 0:
            cell.set_text_props(weight="bold")


def plot_classes(data: dict, include_no_gesture: bool):
    counts = dict(data["target_counts"])
    if include_no_gesture:
        counts = {NO_GESTURE: data["no_gesture_count"], **counts}
    figure, ax = plt.subplots(figsize=(7, 5.6 if include_no_gesture else 5.3))
    _bars(ax, counts, counts.values(),
          [ORANGE if name == NO_GESTURE else BLUE for name in counts])
    ax.set_xlabel("Hand instances (included only)")
    title = ("Hand instances per label, including no_gesture" if include_no_gesture
             else "Hand instances per target gesture (18 classes)")
    note = (f"no_gesture is {data['no_gesture_count'] / np.mean(list(data['target_counts'].values())):.1f}x "
            "the average target class" if include_no_gesture
            else f"Largest / smallest class = {data['imbalance_ratio']:.3f}")
    ax.set_title(f"{title}\n{note}")
    return figure


def plot_composition(data: dict):
    after = data["after"]
    figure, axes = plt.subplots(1, 2, figsize=(8, 3.8))
    panels = [
        ("Hand level: label type", ["Target gesture", "no_gesture"],
         [after["target_instances"], after["no_gesture_instances"]], "hands"),
        ("Image level: hands per image", ["One hand", "Two or more"],
         [data["single_hand_images"], data["multiple_hand_images"]], "images"),
    ]
    for ax, (title, names, values, unit) in zip(axes, panels):
        total = sum(values)
        wedges, _ = ax.pie(values, colors=[BLUE, ORANGE] if unit == "hands" else [BLUE, "#9bbfee"],
                           startangle=90, counterclock=False,
                           wedgeprops={"width": 0.38, "edgecolor": "white", "linewidth": 2})
        ax.text(0, 0, f"{total:,}\n{unit}", ha="center", va="center")
        ax.legend(wedges, [f"{n}: {v:,} ({v / total:.1%})" for n, v in zip(names, values)],
                  loc="upper center", bbox_to_anchor=(0.5, 0.05), frameon=False)
        ax.set_title(title)
    return figure


def plot_size_histograms(manifest: pd.DataFrame, data: dict):
    kept = manifest[manifest["status"] == "include"]
    limit = float(np.ceil(kept[list(SIZE_COLUMNS)].stack().quantile(0.995) / 10) * 10)
    bins = np.arange(0, limit + 4, 4)
    figure, axes = plt.subplots(3, 1, figsize=(7, 7.5), sharex=True, sharey=True)
    for ax, (column, title) in zip(axes, SIZE_COLUMNS.items()):
        ax.hist(kept[column], bins=bins, color=BLUE, edgecolor="white", linewidth=0.3)
        _threshold_lines(ax)
        below = data["below_threshold"][column]
        beyond = int((kept[column] > bins[-1]).sum())
        ax.text(0.99, 0.92, "\n".join(f"< {t} px: {below[str(t)]:,}" for t in THRESHOLDS_PX)
                + f"\nbeyond axis: {beyond:,}\nmedian: {data['sizes'][column]['median']:.1f} px",
                transform=ax.transAxes, ha="right", va="top", fontsize=8)
        ax.set_title(title, pad=12)
        ax.set_ylabel("Hands")
        ax.yaxis.grid(True)
    axes[-1].set_xlabel("Pixels (4 px bins); dashed lines at 20, 32, 48 px")
    figure.suptitle(f"Hand box sizes, {len(kept):,} included hands", x=0.02, ha="left")
    figure.tight_layout()
    return figure


def plot_size_scatter(manifest: pd.DataFrame):
    kept = manifest[manifest["status"] == "include"]
    figure, ax = plt.subplots(figsize=(6.5, 6.5))
    for is_none, color, name in ((False, BLUE, "Target gesture"), (True, ORANGE, NO_GESTURE)):
        part = kept[(kept["label"] == NO_GESTURE) == is_none]
        ax.scatter(part["width_px"], part["height_px"], s=3, alpha=0.15, color=color,
                   linewidths=0, rasterized=True, label=f"{name} ({len(part):,})")
    top = float(kept[["width_px", "height_px"]].max().max()) * 1.03
    ax.plot([0, top], [0, top], color=MUTED, linewidth=0.8, label="width = height")
    _threshold_lines(ax, vertical=True)
    _threshold_lines(ax, vertical=False)
    ax.set(xlim=(0, top), ylim=(0, top), aspect="equal",
           xlabel="Box width (pixels)", ylabel="Box height (pixels)")
    legend = ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0.14, 1.0), markerscale=3)
    for handle in legend.legend_handles:
        handle.set_alpha(1)
    ax.set_title("Box width against height, one point per hand\nDashed lines at 20, 32, 48 px", pad=14)
    return figure


def plot_size_by_label(manifest: pd.DataFrame, data: dict):
    kept = manifest[manifest["status"] == "include"]
    order = list(data["median_shorter_side_by_label"])
    figure, ax = plt.subplots(figsize=(7, 6.5))
    boxes = ax.boxplot(
        [kept.loc[kept["label"] == name, "min_side_px"] for name in order],
        orientation="horizontal", tick_labels=order, patch_artist=True, widths=0.65,
        flierprops={"marker": ".", "markersize": 2, "markerfacecolor": MUTED,
                    "markeredgewidth": 0, "alpha": 0.4},
        medianprops={"color": INK, "linewidth": 1.2},
    )
    for patch, name in zip(boxes["boxes"], order):
        patch.set(facecolor=ORANGE if name == NO_GESTURE else "#9bbfee", edgecolor=MUTED)
    for line in ax.lines[:]:
        line.set_rasterized(True)
    _threshold_lines(ax)
    ax.invert_yaxis()
    ax.set_xlabel("Shorter box side (pixels); dashed lines at 20, 32, 48 px")
    ax.set_title("Hand size by label, smallest median first\n"
                 "Box = middle 50%, line = median, dots = beyond 1.5 x IQR", pad=14)
    return figure


def plot_images_per_participant(data: dict):
    counts = data["images_per_participant_counts"]
    stats = data["images_per_participant"]
    figure, ax = plt.subplots(figsize=(7, 4))
    ax.bar(list(counts), list(counts.values()), width=0.85, color=BLUE)
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter("{x:,.0f}"))
    ax.yaxis.grid(True)
    ax.set(xlabel="Images from one participant ID", ylabel="Participant IDs (log scale)")
    ax.set_title(f"Images per participant ID ({data['after']['participants']:,} IDs)\n"
                 f"median {stats['median']:.0f}, mean {stats['mean']:.2f}, max {stats['max']:.0f}; "
                 f"{counts.get(1, 0):,} IDs have one image")
    return figure


def plot_participants_per_class(data: dict):
    counts = dict(reversed(list(data["participants_per_class"].items())))
    figure, ax = plt.subplots(figsize=(7, 5.3))
    _bars(ax, counts, counts.values(), BLUE)
    ax.set_xlabel("Unique participant IDs (image level)")
    ax.set_title("Participant IDs represented in each gesture class\n"
                 "One ID can appear in several classes, so bars do not add up")
    return figure


def plot_before_after(data: dict):
    names = {"images": "Images", "hand_instances": "Hand instances",
             "target_instances": "Target gesture instances",
             "no_gesture_instances": "no_gesture instances",
             "participants": "Participant IDs", "split_groups": "Split groups"}
    rows = []
    for key, name in names.items():
        before, after = data["before"][key], data["after"][key]
        rows.append([name, f"{before:,}", f"{after:,}", f"{after - before:+,}" if after != before else "0",
                     f"{after / before:.3%}"])
    figure, axes = plt.subplots(2, 1, figsize=(8, 4), height_ratios=[2.2, 1])
    _table(axes[0], rows, ["Measure", "Before", "After", "Change", "Retained"],
           [0.36, 0.16, 0.16, 0.14, 0.16])
    axes[0].set_title("Before and after cleaning (a table: the changes are too small to see as bars)")
    status = data["hand_status"]
    _table(axes[1], [[f"{status[s]:,}" for s in ("include", "review", "exclude")]],
           ["Included hands", "Held for review", "Excluded"], [0.32, 0.32, 0.32])
    figure.tight_layout()
    return figure


def plot_quality_flags(data: dict):
    flags, per_hand = data["flag_counts"], data["hands_by_number_of_flags"]
    total = data["after"]["hand_instances"]
    flagged = total - per_hand.get(0, 0)
    figure, axes = plt.subplots(2, 1, figsize=(7, 6.2), height_ratios=[2.4, 1.2])
    _bars(axes[0], flags, flags.values(), BLUE)
    axes[0].set_title("Hands carrying each warning flag (flags overlap)\n"
                      f"Bars sum to {sum(flags.values()):,}, but only {flagged:,} hands have a flag\n"
                      "small_hand = 20 to under 32 px; extremely_small = under 20 px")
    _bars(axes[1], [f"{k} flags" if k != 1 else "1 flag" for k in per_hand], per_hand.values(), BLUE)
    axes[1].set_title(f"Each hand counted once, by its number of flags (total {total:,})")
    axes[1].set_xlabel("Included hands")
    figure.tight_layout()
    return figure


def _show_sample(ax, root: Path, rows: pd.DataFrame):
    image = cv2.imread(str(root / rows["image_path"].iloc[0]))
    if image is None:
        raise ValueError(f"Cannot read sample image {rows['image_path'].iloc[0]}")
    ax.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))  # OpenCV is BGR, Matplotlib expects RGB
    height, width = image.shape[:2]
    for row in rows.itertuples():
        color = ORANGE if row.label == NO_GESTURE else BLUE
        x, y = row.bbox_x * width, row.bbox_y * height
        ax.add_patch(Rectangle((x, y), row.bbox_w * width, row.bbox_h * height,
                               fill=False, edgecolor=color, linewidth=1.5))
        ax.text(x, max(y - 3, 8), row.label, fontsize=7, color="white", va="bottom",
                bbox={"facecolor": color, "edgecolor": "none", "pad": 1})
    ax.axis("off")


def plot_samples(manifest: pd.DataFrame, root: Path, image_ids: list[str], columns: int = 6):
    rows = int(np.ceil(len(image_ids) / columns))
    figure, axes = plt.subplots(rows, columns, figsize=(2.1 * columns, 3 * rows), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, image_id in zip(axes.flat, image_ids):  # one image decoded at a time
        hands = manifest[manifest["image_id"] == image_id]
        _show_sample(ax, root, hands)
        ax.set_title(hands["folder_gesture"].iloc[0], loc="center")
    figure.tight_layout()
    return figure


def create_figures(manifest: pd.DataFrame, data: dict, root: Path, output: Path) -> list[Path]:
    grid_ids, multiple_id = select_samples(manifest)
    saved: list[Path] = []
    with plt.rc_context(STYLE):
        aggregate = [
            ("01_class_distribution_targets", lambda: plot_classes(data, False)),
            ("02_class_distribution_all_labels", lambda: plot_classes(data, True)),
            ("05_hand_composition", lambda: plot_composition(data)),
            ("06_box_size_histograms", lambda: plot_size_histograms(manifest, data)),
            ("07_box_width_vs_height", lambda: plot_size_scatter(manifest)),
            ("08_hand_size_by_label", lambda: plot_size_by_label(manifest, data)),
            ("09_images_per_participant", lambda: plot_images_per_participant(data)),
            ("10_participants_per_class", lambda: plot_participants_per_class(data)),
            ("11_before_after_cleaning", lambda: plot_before_after(data)),
            ("12_quality_flags", lambda: plot_quality_flags(data)),
        ]
        for name, draw in aggregate:
            saved += _save(draw(), output, name)
        # Photographs of people: PNG only.
        saved += _save(plot_samples(manifest, root, grid_ids), output, "03_gesture_samples", pdf=False)
        single = plot_samples(manifest, root, [multiple_id], columns=1)
        single.set_size_inches(4, 5.5)
        saved += _save(single, output, "04_multiple_hand_sample", pdf=False)
    return saved
