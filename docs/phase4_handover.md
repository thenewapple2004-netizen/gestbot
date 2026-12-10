# Phase 4 handover: preprocessing and Random Forest baseline

Written at the end of Phase 3. Nothing in "Plan" is implemented.

## Architecture

Modular monolith, Python 3.11, CPU, Windows, package `gesturecontrol` under `src/`.

| Part | Modules | Scripts |
|---|---|---|
| Dataset | `dataset/{extraction,analysis,quality,visualization}.py` | `extract_dataset`, `analyze_dataset`, `assess_quality`, `visualize_dataset` |
| Vision | `vision/{config,model_assets,hand_landmarker,camera,preview,drawing,pipeline}.py` | `download_hand_model`, `webcam_preview`, `webcam_smoke`, `hand_preview`, `verify_hand_landmarker` |
| Isolation | `vision/{isolation,isolated_worker,isolated_client}.py` | `verify_isolation`, `run_tests_isolated`, `benchmark_isolated` |
| Evaluation | `evaluation/{sampling,geometry,benchmark}.py` | `benchmark_detection`, `report_benchmark` |
| Features | `features/{normalization,synthetic}.py` | `pilot_features` |

## Network isolation (mandatory)

MediaPipe starts only inside the no-network AppContainer; `HandLandmarker` raises `IsolationRequiredError` elsewhere. Use `IsolatedImageLandmarker` (dataset) or `IsolatedVideoLandmarker` (webcam). See [privacy.md](privacy.md).

## Landmark extraction (approved)

Full original image, IMAGE mode, `num_hands=2`, all confidence thresholds 0.5, no square padding, no crop recovery. Load with `cv2.imread` (manifest sizes assume it). Match detections to annotations one to one with `evaluation.geometry.match`; thresholds in `configs/detection_benchmark.json` (IoU 0.3, 0.5 of landmarks inside, ambiguity margin 0.1).

Model: MediaPipe HandLandmarker float16 version 1, Apache-2.0, 7,819,105 bytes, SHA-256 `fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1`. MediaPipe 0.10.35.

## Features

For landmark i with normalized (x, y, z), image width W and height H:

    p_i = (x_i*W, y_i*H, z_i*W)
    s   = mean over k in {5, 9, 13, 17} of ||p_k - p_0||
    f_i = (p_i - p_0) / s          reject if s < 1 pixel

Output: 63 float32 values `x0, y0, z0 ... x20, y20, z20`. No rotation or left/right reflection.

- Schema `wrist-palm-v1`, fingerprint `9ff5b8407134f6ed`; extraction fingerprint `7dfbb64c62235788`.
- Store `feature_metadata(spec, options)` with every feature file and model; call `check_compatible` and `validate_features` when loading.
- Metadata only, not input: handedness and score, world landmarks. Never inputs: label, participant, split group, image ID, folder, boxes, flags.

## Data

- Manifest: `data/processed/hand_manifest.csv` (private); use `status == "include"`.
- 31,832 images, 38,883 hands (31,832 target, 7,051 `no_gesture`), 7,969 split groups, 1 hand held for review.
- Benchmark-reserved groups: `data/processed/benchmark_groups.json` (private), 378 groups holding 4,067 included hands. They may be used for training or validation, **never for test**. The pilot hands are inside them.

## Splitting requirements

Split by `split_group` only, fixed seed, test part created once and left untouched until the end, class proportions and detection survivors checked per part. Preprocessing and model choices use training and validation only. Wording: "grouped by participant ID with known overlaps merged", not "person-independent".

## Extraction failures

Keep one record per included hand with a status: `ok`, `not_detected`, `ambiguous`, `invalid` (normalization rejected it) or `error`, with the reason. Never give a label to an unmatched detection.

## IMAGE and VIDEO modes

IMAGE treats pictures independently; VIDEO tracks across ordered frames with increasing timestamps. On the same still image, features differed by a median 0.128 palm units (largest value per hand, 24 hands) and palm size by a median 4.5%. Measure live accuracy; do not assume it equals dataset accuracy.

## Known limitations

- Small hands: full-image success on the sample was 22% below 20 px against 95% at 48 px and above. Survivors will lean towards larger hands.
- `no_gesture` was found less often (64% against 80% for gestures), includes object-holding hands, and is about four times a target class. **Decide whether and how to use it.**
- `_inverted` classes are back-of-hand views with fingers up. A right-hand inverted gesture resembles a left-hand plain one in x and y.
- Expected usable hands about 33,600, an estimate from a 1,069-hand sample.
- MediaPipe warns about non-square images; square padding did not change benchmark success meaningfully.

## Measured after extraction (Tasks 1 and 2)

32,936 usable hands of 38,883 (84.7%); `no_gesture` 4,798. Details in [progress.md](progress.md). Feature exploration used development groups only; keep it that way until the test part is untouched and final. Step 1 below is done.

## Frozen split (Task 3)

Seed 42, `configs/split.json`, files in `data/processed/splits/`. Train 23,059, validation 4,937, test 4,940 usable hands. Train with `splits.load_partition("train" | "validation", SPLITS, FEATURES, nz.feature_metadata(spec, options))`. Use validation for all choices. Call `load_final_test` once, after model and thresholds are fixed. Do not delete `split.json` to make a new split. Report detection success from the partition files (failed hands are listed there) next to classification scores. Steps 1 and 3 below are done.

## Baseline model (Task 4)

`random_forest_baseline_v1` is trained on the training partition; see [model.md](model.md). Next: validation evaluation, only with the owner's approval. Steps 1 to 4 below are done except the validation metrics in step 4.

## Baseline evaluation (Task 5)

Validation accuracy 0.9615, macro F1 0.9587; see [model.md](model.md). Next step needs the owner's approval. For live use load with `n_jobs=1`. The test set is still unused.

## Candidates (Task 6)

E8 (geometry plus left-hand mirroring) is recommended, pending approval; see [model.md](model.md). Load with `experiments.load_candidate`, pass predicted handedness, `n_jobs=1`. Provisional threshold 0.80. Choose the model before any use of the test set.

## Live recognition (Task 7)

E8 is the approved provisional candidate with threshold 0.80; E4 and the baseline are fallbacks, switched only by the owner's decision.

    python scripts/live_recognition.py          # free preview
    python scripts/live_recognition.py --test   # guided test, about 50 trials

Offline and live interfaces give identical probabilities (4,937 validation, 23,059 training hands). Webcam runs: 15.6 FPS, total median 49 ms, p95 113 ms over 292 s (a 25 s run gave 10.7 FPS); targets of 20 FPS and 100 ms are not met. The forest call was then made about 10 times faster with identical probabilities (replay, one hand: 10.2 to 14.0 FPS); MediaPipe is now the main cost, and no webcam run with hands has been made since (`scripts/benchmark_live.py`). **Open:** the guided physical test, so there is no live accuracy yet; handedness stability; the speed gap. Limits: uncalibrated scores, no smoothing, frames of one trial are correlated, one tester and one camera. See [model.md](model.md).

## Plan for Phase 4

1. **Resumable extraction:** one image at a time, results appended in chunks, finished image IDs skipped on restart, progress and time estimate printed, features and failures cached privately with the metadata above. A changed fingerprint starts a new cache. Restart the worker if it stops.
2. **Pilot training first:** a few thousand hands from training groups only, to check the whole chain before using all data.
3. **Split** by group as above.
4. **Baseline:** scikit-learn Random Forest on the 63 features, fixed `random_state`; report per-class precision, recall, F1, macro-F1 and the confusion matrix on validation.
5. **Handedness experiments** on validation only: (a) 63 features, (b) mirror left hands using MediaPipe handedness, (c) add handedness as a feature. Check the inverted pairs separately.

## Reproducibility

`requirements.lock.txt`, fixed seeds, config files, schema and extraction fingerprints, split-group lists, and the model checksum.

## Open academic and licensing items

- Supervisor approval of HaGRID in place of an IEEE DataPort dataset: **pending**.
- Whether trained models or landmark tables are Adapted Material under the HaGRID licence, and may be shared: **unresolved**. Publish neither before asking.
