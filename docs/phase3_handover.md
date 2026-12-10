# Phase 3 handover: computer vision and feature engineering

Written at the end of Phase 2. Phase 3 Task 1 (model setup and static-image detection) is now done, see [model_assets.md](model_assets.md); the rest is not implemented. Dataset details are in [dataset.md](dataset.md).

## Current architecture

Modular monolith, Python 3.11, CPU only, package `gesturecontrol` under `src/`.

| Module | State |
|---|---|
| `dataset/extraction.py` | Safe, all-or-nothing ZIP extraction |
| `dataset/analysis.py` | Image and hand tables, descriptive statistics |
| `dataset/quality.py` | Validation, duplicate checks, split groups, manifest |
| `dataset/visualization.py` | Report figures from the manifest |
| `vision/`, `features/`, `models/`, `evaluation/`, `utils/` | Empty packages |

| Script | Writes |
|---|---|
| `verify_environment.py` | Console checks only |
| `extract_dataset.py` | `data/raw/hagrid/` |
| `explore_dataset.py` | Console output only |
| `analyze_dataset.py` | `artifacts/results/` |
| `assess_quality.py` | `data/processed/hand_manifest.csv`, `artifacts/results/quality_*` |
| `visualize_dataset.py` | `artifacts/results/visualizations/` |

## Paths and configuration

- Dataset root: `data/raw/hagrid/hagrid-sample-30k-384p/`
- Manifest: `data/processed/hand_manifest.csv` (private, not in Git)
- Participant links: `configs/same_person_links.json` (private, not in Git)
- Versions: `requirements.txt`, `requirements.lock.txt` (MediaPipe 0.10.35, OpenCV 4.14.0.94, NumPy 2.4.6)

## Manifest schema (one row per hand)

| Column | Meaning |
|---|---|
| `instance_id` | `<image_id>_<hand_index>` |
| `image_path` | Relative to the dataset root |
| `image_id`, `folder_gesture`, `hand_index` | Source image, its folder, position in the annotation |
| `label`, `hand_role` | Gesture or `no_gesture`; `target` or `no_gesture` |
| `bbox_x`, `bbox_y`, `bbox_w`, `bbox_h` | Fractions of image size, original values |
| `image_width`, `image_height`, `width_px`, `height_px` | Pixels |
| `participant_id`, `split_group` | Split by `split_group` |
| `status`, `reasons`, `flags` | **Use `status == "include"`**; `;`-separated codes |

Read `reasons`, `flags` and `split_group` as text.

Included: 31,832 images, 38,883 hands (31,832 target, 7,051 `no_gesture`), 7,969 split groups. Held for review: 1. Hands under 32 px: 8,633. Hands with any flag: 9,327.

## Known data concerns

Small hands (22.2% under 32 px, uneven across classes); `no_gesture` about 4 times a target class; participant overlap only partly checked; inverted gesture pairs differ by which side of the hand is shown (see the correction below).

## MediaPipe integration (recommendations)

- Use the Tasks Hand Landmarker in IMAGE mode with `num_hands=2`.
- The model is downloaded and pinned (`configs/hand_landmarker.json`). Use `gesturecontrol.vision.hand_landmarker.HandLandmarker`.
- The model card lists hands holding objects as out of scope, which affects some `no_gesture` hands.
- Load with `cv2.imread`, as the manifest sizes assume, and convert BGR to RGB.
- Process one image at a time and write results incrementally, so a run can resume.
- Check MediaPipe's handedness convention empirically before relying on it.

## Matching detections to annotations

1. Build a box around each detected hand's 21 landmarks, in pixels of the original image.
2. Compare it with each annotated box of that image by intersection over union (IoU).
3. Assign one-to-one, best overlap first. A detection or box is used once.
4. Choose the minimum IoU on a small inspected sample. Landmark boxes can be tighter than annotated boxes, so also try "landmark centre inside the box".
5. Never give a label to an unmatched detection. Record unmatched boxes as detection failures.

## Detection measurements to record

- Matched hands ÷ included hands: overall, per label, per size band (under 20, 20 to 32, 32 to 48, 48 and over) and per flag.
- Extra detections, ambiguous matches and processing time per image.
- Hands surviving per class and per split group, to see whether balance is lost.

## Experiment: full image against padded crop (proposal)

Compare detection on (a) the whole image and (b) a crop around the annotated box with padding (for example 25%, 50% and 100%, with and without upscaling). Map crop coordinates back to the original image.

**Caveat:** a live webcam has no annotated box. Crop results are an upper bound unless live inference gets its crop from a detector or tracker. Train and run on features produced the same way.

**Task 4 update:** these were benchmarked on a sample; see [progress.md](progress.md). The split groups listed in `data/processed/benchmark_groups.json` (private) must stay out of the test set.

**Privacy:** run MediaPipe only through the sandbox (`vision/isolated_client.py`); see [privacy.md](privacy.md).

## Preserving orientation (requirement)

**Correction (Task 5):** the `_inverted` classes in this data are back-of-hand views with fingers up, not rotated hands. See [progress.md](progress.md).

`peace`/`peace_inverted`, `stop`/`stop_inverted` and `two_up`/`two_up_inverted` depend on hand orientation (front or back).

- Normalize position (for example, relative to the wrist) and scale.
- Do not rotate hands to a common angle without testing that these pairs stay separable.
- Convert normalized landmarks to pixels before computing distances, because aspect ratios vary.
- Test any mirroring against how the webcam image is displayed.

## Future group-based splitting

- Split by `split_group`, never by image, hand or `participant_id`.
- Use a fixed seed, check class proportions and detection survivors in each part, and keep the test part untouched until the end.
- Choose preprocessing options using training and validation data only.
- Describe results as "grouped by participant ID with known overlaps merged", not "person-independent".

## Decisions needed before Phase 3

1. Supervisor approval of HaGRID instead of IEEE DataPort.
2. Whether and how `no_gesture` is used for training.
