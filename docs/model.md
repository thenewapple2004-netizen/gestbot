# Gesture classifier: Random Forest

**Provisional model: E8, validation accuracy 97.47% (baseline 96.15%). The test set has not been used.**

The first sections describe the baseline.

## What it is

- Input: 63 float32 features (`wrist-palm-v1`), no scaling, PCA or selection.
- Output: 19 classes (18 gestures and `no_gesture`), with `predict_proba` in the order of `classes_`. Probabilities are vote averages, not calibrated confidence.
- Data: the training partition only (23,059 hands).
- Configuration: `configs/random_forest.json`: 100 trees, Gini, unlimited depth, `min_samples_split` 2, `min_samples_leaf` 1, `sqrt` features, bootstrap, no class weights, seed 42, `n_jobs` 2. These are starting choices, not tuned.

## Measured (2026-12-10, i5-1135G7, CPU)

| Item | Value |
|---|---|
| Fit time | 11.1 s wall, 22.1 s CPU (a second run took 14.2 s) |
| Peak process memory | 249 MB |
| Trees / nodes / leaves | 100 / 253,214 / 126,657 |
| Depth (min, median, max) | 24, 28, 37 |
| File | `artifacts/models/random_forest_baseline_v1.joblib`, 54,750,417 bytes |
| SHA-256 | `006d99a5a1807539a30765cd19da359487da016f0138e0edfed3c77e46f91dc6` |
| Training-set accuracy | 1.000 (resubstitution only, expected for fully grown trees) |

## Validation results (2026-12-10, 4,937 hands, 1,109 split groups)

| Measure | Value |
|---|---|
| Accuracy (95% group bootstrap) | 0.9615 (0.955 to 0.967) |
| Macro F1 (95%) | 0.9587 (0.952 to 0.965) |
| Balanced accuracy / macro precision / recall | 0.9590 / 0.9588 / 0.9590 |
| Weighted precision / recall / F1 | 0.9617 / 0.9615 / 0.9615 |
| Top-2 / top-3 accuracy | 0.9868 / 0.9917 |
| Log loss | 0.265 (0.080 from 11 hands given probability 0) |
| Gap to training accuracy | 3.85 points |
| Gesture hands only | 0.957 |
| `no_gesture` | precision 0.990, recall 0.987; 9 of 719 called a gesture; 7 of 4,218 gestures called `no_gesture` |
| Detection-aware (all 5,834 annotated hands) | 0.814; gesture hands only 0.845 |

Most frequent errors: `two_up`→`peace` 15, `three`→`four` 13, `call`→`like` 10, `peace`→`two_up` 10, `peace_inverted`↔`two_up_inverted` 9 each way. Plain against inverted gestures is rarely confused (at most 5 in one direction).

Classifier latency, one hand, `n_jobs=1`: median about 8 ms (p95 9 to 11 ms); `n_jobs=2` is slower (24 to 40 ms). Model load about 0.29 s. This excludes camera and MediaPipe.

Reproduce: `python scripts/evaluate_baseline.py` (private outputs in `artifacts/results/evaluation/baseline_v1/`).

## Candidate experiments (Task 6, 2026-12-10)

`python scripts/run_experiments.py`, rules fixed beforehand in `configs/experiments.json`; train and validation only. Private outputs in `artifacts/results/experiments/task6_v1/` and `artifacts/models/experiments/`.

| Model | Change | Accuracy | Macro F1 | Macro F1 difference, 95% | MB |
|---|---|---|---|---|---|
| baseline | | 0.9615 | 0.9587 | | 54.8 |
| E1 | leaf 2 | 0.9595 | 0.9566 | -0.52 to +0.08 | 44.9 |
| E2 | depth 20 | 0.9585 | 0.9555 | -0.59 to -0.05 | 51.2 |
| E3 | 200 trees | 0.9611 | 0.9584 | -0.24 to +0.19 | 109.7 |
| E4 | + geometry | 0.9731 | 0.9709 | +0.79 to +1.65 | 29.4 |
| E5 | mirror Left | 0.9702 | 0.9678 | +0.51 to +1.32 | 39.4 |
| E6 | + handedness | 0.9629 | 0.9603 | -0.10 to +0.44 | 51.1 |
| E7 | balanced weights | 0.9605 | 0.9574 | -0.41 to +0.16 | 55.5 |
| E8 | E4 + E5 | 0.9747 | 0.9725 | +0.95 to +1.84 | 24.7 |

Intervals are in percentage points. **Approved as provisional candidate: E8** (`random_forest_exp_e8_v1`): `no_gesture` recall 0.994, 4 false commands from `no_gesture`, weakest class `three` 0.945, training accuracy 1.000, detection-aware 0.825. Latency is about the same as the baseline (8 ms in one run, 14 ms in a slower run); the 5 ms goal is not met.

### Geometric features (`geom-v1`)

33 values from the 63 coordinates (`features/geometry_features.py`): 14 distances (adjacent fingertips, thumb relations, wrist to each tip), 5 straightness ratios (tip-to-base over the sum of the three segments), 10 joint angles divided by pi, 4 spread angles between neighbouring fingers. E8 input: the 63 coordinates (x negated when MediaPipe predicts Left), then the 33 values.

    candidate = experiments.load_candidate(folder, "random_forest_exp_e8_v1", current)
    candidate.predict_proba(X, handedness)

**E8 depends on predicted handedness**, so MediaPipe must receive the unflipped frame, as the current pipeline does. E4 (0.9731) is the alternative without this dependence.

### Provisional rejection threshold

0.80 for E8: coverage 93.0%, accuracy among accepted 99.4%, 91.8% of gesture hands accepted and correct, wrong-gesture commands 28 (117 without rejection), no false command from `no_gesture`. Chosen on validation, uncalibrated; live check pending.

## Earlier improvement hypotheses (written before Task 6)

1. Fingertip distance or angle features for `two_up`/`peace`, `three`/`four`, `call`/`like`. Needs a new feature schema.
2. More trees: smoother probabilities and fewer zeros, at a cost in size and latency.
3. Larger `min_samples_leaf` or a depth limit: smaller, faster model; effect on accuracy unknown.
4. Class weights and handedness mirroring: low priority, since neither `no_gesture` nor inverted pairs are the weak point.

Each comparison on validation makes its score a little optimistic; the test set stays sealed until choices are final.

## Reproduce

    python scripts/train_random_forest.py --pilot
    python scripts/train_random_forest.py

If the model exists, the second command retrains in memory and checks that probabilities match; it never overwrites. A new configuration needs a new `version`. Diagnostics are private, in `artifacts/results/models/`.

## Load

    from gesturecontrol.models import random_forest as rf
    classifier = rf.load_model(MODELS, "random_forest_baseline_v1", nz.feature_metadata(spec, options))
    classifier.predict_proba(X)

**Only load model files you made yourself.** Joblib uses pickle, so loading a file can run any code inside it. `load_model` checks the metadata, library version and checksum before unpickling, but someone who can replace both files defeats the checksum.

## Limits

- The model and its metadata stay out of Git and are not uploaded: HaGRID redistribution terms are unresolved.
- It only sees hands that MediaPipe detects.
- `no_gesture` in this dataset is mostly a person's other, resting hand. Arbitrary hand shapes in a webcam may be read as gestures.
- Probabilities are not calibrated; frame-level false activations are unmeasured.
- Trained on IMAGE-mode features; the webcam uses VIDEO mode.
- Feature importance is impurity-based, from training data, and shared between correlated features. Exploratory only.
- Inside the no-network sandbox only `n_jobs=1` works.
- The loader streams `features.npz` and keeps only the requested rows. This is a software guard, not access control.

## Still to verify

Test performance, the guided physical test (live behaviour with VIDEO-mode features), frame-level false activations.

## Live recognition (Task 7, 2026-12-10)

E8 is the provisional production candidate, approved by the owner. E4 and the baseline remain as fallbacks and are never selected automatically.

    python scripts/live_recognition.py                # free preview
    python scripts/live_recognition.py --test         # guided trials you confirm
    python scripts/verify_live_recognition.py         # offline against live interface

Pipeline: unflipped frame, MediaPipe VIDEO mode in the no-network sandbox, 21 landmarks, then in the parent process `normalization.hand_features`, `experiments.apply` (mirror Left, add 33 geometric values) and one batched `predict_proba` with `n_jobs=1`. The preview is mirrored for display only. Settings: `configs/live_recognition.json`.

| Shown | Meaning |
|---|---|
| gesture name and score | top class at 0.80 or higher |
| `no_gesture` | the model's "no command" class, 0.80 or higher |
| `Uncertain` | top score below 0.80 |
| invalid features | normalization rejected the hand; no prediction |
| nothing | no hand detected in this frame |

The score is an uncalibrated vote share, not a probability of being correct. Results are cleared every frame and there is no temporal smoothing.

### Speed (CPU, 640x480, milliseconds)

| Stage | Webcam median | Webcam p95 | Replay median | Replay p95 |
|---|---|---|---|---|
| MediaPipe in the worker | 47.0 | 114.6 | 52.2 | 84.4 |
| Pipe overhead | 4.2 | 6.7 | 3.5 | 5.5 |
| Normalization | 0.4 | 1.1 | 0.3 | 0.6 |
| Geometric features | 3.9 | 6.7 | 2.0 | 3.3 |
| Random Forest | 36.3 | 50.0 | 18.5 | 27.2 |
| Drawing | 13.5 | 24.4 | 11.0 | 19.3 |
| Total per frame | 64.3 | 177.8 | 86.6 | 126.6 |
| Processed FPS | 10.7 | | 12.0 (no camera) | |

Means (webcam / replay): MediaPipe 54.1 / 53.7, forest 37.0 / 18.5, total 77.1 / 83.1. Normalization, geometry and forest are timed only on frames with a hand. Model load about 0.08 to 0.09 s, sandbox start 7 to 10 s, camera open 1.3 s.

The 20 FPS and under 100 ms targets are not met. The webcam run had very few frames with hands (22 of 220), and the laptop had about 20% background load. The forest took 37 ms there against 18 ms in the replay and 8 ms offline; CPU contention or Windows scheduling of a background-started process may explain it, but this is not verified.

### Performance investigation (2026-12-10, after Task 7 review)

Laptop: i5-1135G7 (4 cores, 8 logical), 16 GB, plugged in, Balanced power plan. `python scripts/benchmark_live.py --rounds 6 --label benchmark_repeat`: the same replayed validation frames through the sandboxed worker, three variants in rotating order, 2,760 frames each. Median / p95 ms:

| Frames | No classifier | Before | After | FPS (no / before / after) |
|---|---|---|---|---|
| no hand | 42 / 91 | 44 / 91 | 42 / 86 | 22.4 / 21.1 / 22.3 |
| one hand | 67 / 114 | 96 / 175 | 73 / 117 | 15.0 / 10.2 / 14.0 |
| two hands | 59 / 124 | 85 / 149 | 71 / 111 | 15.7 / 11.7 / 14.1 |
| all | 50 / 111 | 66 / 157 | 63 / 110 | 16.9 / 12.6 / 15.9 |

Replay has no camera wait or window. The computer was 30 to 34% busy in all three variants. A first three-round run (`benchmark.json`) is **not usable for totals**: other programs were busier during the "after" runs (41% against 28%) and MediaPipe, which was unchanged, ran slower.

**Cause found and fixed.** scikit-learn sends each of the 100 trees through its parallel-job code and re-checks the input, even with `n_jobs=1`. `Recognizer.predict_proba` now calls the trees directly, in the same order. Forest median in the pipeline: 18.2 to 1.7 ms; alone, one hand: 20.0 to 1.5 ms back to back and 14.1 to 1.1 ms with 30 ms pauses. Probabilities are identical (largest difference 0.0 on all 4,937 validation and 23,059 training hands; no label or rejection mismatch). Offline evaluation still uses scikit-learn, so this stays an independent check. Model, trees and threshold are unchanged.

**Checked.** `n_jobs` is 1; the model file is loaded once (tested); two hands use one batched call; geometry costs about 1.7 ms and normalization 0.25 ms; the pipe about 3 ms; drawing 6 to 14 ms (its parts take about 4 ms when timed alone). Memory: parent 270 MB, worker 189 MB, no growth problem seen. The pipeline is serial and uses about 0.25 (parent) plus 0.8 (worker) processor cores.

**What limits speed now.** MediaPipe in the worker: median 16 ms in one quiet 20 s webcam run, 30 ms in the 292 s run, 32 to 55 ms in the replays. The reason for this spread was not isolated; other programs (browser, IDE, an installer) and processor power management are candidates. Camera acquisition adds a median 8 to 10 ms when the loop is busy and the window about 2 to 4 ms.

**After the change, on the webcam:** only a 20 s run with no hand: 28.2 FPS, total processing median 21 ms. A webcam run with hands after the change has **not** been done.

The first speed tables above were measured before this change. The "22 FPS before the classifier" figure was one run; other runs without a classifier gave 14.7 FPS.

### Background camera capture: feasibility (not implemented)

Prototype on the real webcam, 150 frames per row, processing replaced by a sleep (so gains are an upper bound), no inference:

| Simulated processing | Synchronous FPS | One-slot reader FPS | Frame age at start, median / p95 | Camera frames skipped per 150 processed |
|---|---|---|---|---|
| 40 ms | 20.1 | 24.1 | 16 / 32 ms | 36 |
| 55 ms | 15.8 | 17.9 | 17 / 39 ms | 102 |
| 75 ms | 11.7 | 13.2 | 19 / 39 ms | 192 |

- **Benefit:** the camera wait (median 7 to 10 ms) overlaps with processing. The replay's one-hand processing was about 73 ms, so this alone would not reach 20 FPS there; it needs processing of roughly 45 ms or less.
- **Design:** one reader thread owns the camera and writes a single slot (sequence number, capture time, frame); the main thread waits for a new sequence number and keeps the window. Needed: a lock or condition variable, no reuse of a processed frame, reader errors passed to the main thread, a timeout that clears predictions if the camera stalls, stop and join before release, and capture times for MediaPipe's increasing timestamps.
- **Stale frames:** a frame can wait in the slot; show nothing older than a set limit, and in guided trials count only frames captured after the countdown.
- **Latency:** per-frame processing is unchanged. The age of a frame when processing starts is bounded; the synchronous loop's camera buffering delay was not measured, so no latency gain is claimed.
- Needs the owner's approval.

### Handedness stability

The 25 s run had 29 consecutive single-hand frame pairs, too few to conclude anything.

### Longer webcam run (292 s, no confirmed trials)

15.6 processed FPS. Total per frame median 49 ms, mean 54 ms, p95 113 ms. Medians: MediaPipe 29.6, pipe 2.1, normalization 0.16, geometry 1.1, forest 10.5 (p95 30), drawing 9.4. 2,110 frames had one hand and 34 two. Handedness flipped 2 times in 2,091 consecutive single-hand pairs, with no label change on those frames; there were 103 label changes on other frames, which includes deliberate pose changes. Network blocked, no worker connection in 30 checks, camera released, worker exit 0. Both speed targets are still missed, though by much less than in the short run. The guided test records flips and label changes per trial.
