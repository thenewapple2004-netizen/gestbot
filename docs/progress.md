# Category 1 progress

Status values: **Pending**, **In progress**, **Done** (only with evidence).

| # | Deliverable | Phase | Status | Evidence |
|---|---|---|---|---|
| 1 | Initialize Git repository and modular project structure | 1 | Done | Structure committed (`df53e93`) |
| 2 | Configure Python 3.11 virtual environment | 1 | Done | `.venv` runs Python 3.11.9 (checked 2026-12-09) |
| 3 | Install and verify dependencies | 1 | Done | `pip check` clean, verification script passed, installed versions match `requirements.lock.txt`, 64 tests passed (2026-12-10) |
| 4 | Download and validate IEEE DataPort dataset | 2 | In progress | HaGRID substitute downloaded and validated (SHA-256 matches Hugging Face). **Pending: supervisor approval** to replace the IEEE DataPort dataset |
| 5 | Document dataset classes, license and distribution | 2 | Done | [dataset.md](dataset.md): classes, distribution and licence for HaGRID; open licence questions listed there |
| 6 | Implement OpenCV webcam capture | 3 | Done | Webcam capture verified: owner's screenshot shows feed, title, FPS, resolution and camera number; about 30 FPS, 0 failed reads, closed by key |
| 7 | Implement MediaPipe hand landmark detection | 3 | Done | Live detection works in the sandbox; owner's screenshot shows two hands with numbered landmarks and skeletons. Dataset-wide extraction is Phase 4 |
| 8 | Implement reusable feature normalization | 3 | Done | `features/normalization.py`, schema `wrist-palm-v1`, tests; approved by owner |
| 9 | Preprocess pilot dataset | 3 | Done | Pilot only: 152 hands, 113 feature vectors; full preprocessing is Phase 4 |
| 10 | Train baseline Random Forest classifier | 4 | Pending | |
| 11 | Generate initial evaluation metrics | 4 | Pending | |
| 12 | Initialize Overleaf report and project documentation | 4 | Pending | |

The phase numbers are an interpretation of the four-phase plan, not a stated requirement.

## Phase 2, Task 6: data quality verification (2026-12-10)

Reports: `artifacts/results/quality_summary.json` (counts, class distribution, thresholds, limitations). Rebuild with `python scripts/assess_quality.py`.

| Measure | Before | After (`status = include`) | Retained |
|---|---|---|---|
| Images | 31,833 | 31,832 | 99.997% |
| Hand instances | 38,884 | 38,883 | 99.997% |
| Target gestures | 31,832 | 31,832 | 100% |
| `no_gesture` | 7,052 | 7,051 | 99.986% |
| Participant IDs | 7,973 | 7,972 | 99.987% |
| Split groups | 7,970 | 7,969 | 99.987% |

- Status: 38,883 include, 1 review, 0 exclude. The review sample is a `fist`-folder image labelled `no_gesture`; it is not relabelled.
- 9,327 included hands carry at least one warning flag. All 8,633 hands under 32 px are kept.
- Six reviewed image links join six participant IDs into three pairs (7,973 IDs, 7,970 groups). The held sample is its participant's only image.
- Split by `split_group`, not by participant ID.
- 58 tests passed.

**Working thresholds (engineering choices, not dataset requirements):** extremely small: shorter side under 20 px; small: 20 to under 32 px; narrow or short: width or height under 20 px; possibly clipped: within 1 px of the image edge; elongated: width/height above 2.5 or below 0.4; dark or bright: mean grey below 40 or above 220; box boundary tolerance: 0.00001 of image size.

**Limitations:** participant-independent evaluation cannot be guaranteed, because unidentified overlaps may remain. Blur and label correctness were not assessed. The licence was checked later (see Task 8).

**Private files (not in Git):** the dataset, manifest, reports and `configs/same_person_links.json`. Back up the links file, because the assessment stops without it.

## Phase 2, Task 7: data visualization (2026-12-10)

Rebuild with `python scripts/visualize_dataset.py`. Output: `artifacts/results/visualizations/` (12 figures as 300 DPI PNG, 10 also as PDF, plus `chart_statistics.json`). Not in Git.

- Chart numbers reconcile with `quality_summary.json` (all 7 checks true); sample images use random seed 42.
- 64 tests passed.
- Figures 03 and 04 are photographs of identifiable people. Check the dataset license before putting them in a report.

## Phase 2, Task 8: documentation and final verification (2026-12-10)

- Created [dataset.md](dataset.md) and [phase3_handover.md](phase3_handover.md); updated `README.md`.
- Licence read: custom licence reworked from CC BY-SA 4.0, not Creative Commons. Trained-model status unresolved.
- Rerunning analysis, quality and visualization gave identical manifest, reports and PNG figures. Raw files match the ZIP.
- 64 tests passed.
- **Phase 2 tasks 1-8 are complete. Open: supervisor approval of the dataset.**

## Phase 3, Task 1: MediaPipe model setup (2026-12-10)

- `hand_landmarker.task` version 1 downloaded from Google Storage, 7,819,105 bytes, SHA-256 `fbc2a300...607cde1`, Apache-2.0.
- Smoke test (CPU, IMAGE mode): no hand in an empty image; hands found in 9 of 10 sample images; median 22 ms per image. Not an accuracy or detection-rate measurement.
- 87 tests passed; environment verification and `pip check` passed; lock file unchanged.
- HaGRID licence questions and supervisor approval of the dataset remain open.

## Phase 3, Task 2: webcam integration (2026-12-10)

- `vision/camera.py`, `vision/preview.py`, `utils/fps.py`, `configs/webcam.json`.
- Camera 0, 640x480: `msmf` 29.9 FPS measured, `dshow` 10.0 FPS although it reports 30. Default is `msmf`.
- Release and reopen succeeded; 0 failed reads. Indexes 1 and 7 could not be opened.
- Preview ran for 8 s, 241 frames, 29.9 FPS loop. **Pending: owner's visual check.**
- 113 tests passed (no camera needed for them).

### Task 2 owner verification (reported 2026-12-10)

Confirmed by the owner's screenshot: webcam feed, Gestro title, FPS, resolution and camera number. About 30 FPS, 0 failed reads, closed by a key press. **Not physically verified:** mirroring, camera light, window close button.

## Phase 3, Task 3: real-time hand detection (2026-12-10)

- VIDEO mode added to `HandLandmarker`; `vision/drawing.py`, `vision/pipeline.py`, `scripts/hand_preview.py`.
- 30 s live run, 606 timed frames (69 with no hand, 162 with one, 375 with two): 20.9 FPS processed, 30.1 FPS raw capture, inference median 33.8 ms, p95 48.7 ms, 0 failures. Model init 0.08 s, camera 0.91 s.
- 129 tests passed. **Pending: owner's visual check of landmarks, handedness and mirroring.**

MediaPipe warnings observed:
- `inference_feedback_manager`: a model without a single signature; feedback tensors disabled. Appears at load; inference works.
- `landmark_projection_calculator ... NORM_RECT without IMAGE_DIMENSIONS`: its source takes a fallback projection meant for square regions. Check on 12 dataset hands, original against square-padded image: landmark shift median 0.74 px, maximum 3.25 px (6.6% of hand size). This does not isolate the cause, and webcam frames and rotated hands were not tested separately.

### Task 3 visual evidence (owner screenshot, 2026-12-10)

Shows two hands with 21 landmarks each and skeletons following the hands in the mirrored view, labels Left (0.99) and Right (0.94), 640x480, camera 0, 18.2 processed FPS, 94.8 ms for that single frame. The text overlay covers part of one hand. **Not confirmed:** no-hand and one-hand states, which physical hand got which label, landmark numbers, closing by Q/Esc or the window button, camera light. The preview was afterwards stopped from the terminal.

## MediaPipe usage telemetry (found 2026-12-10)

MediaPipe 0.10.35 sends metrics to Google (`play.googleapis.com/log` appears in its library). Google's [MediaPipe terms](https://developers.google.com/edge/mediapipe/legal/tos) say input images are not sent, but performance and utilization metrics are, including general characteristics of processed media. There is [no official opt-out](https://github.com/google-ai-edge/mediapipe/issues/6291). This applies to every run so far. We did not inspect the traffic. **Owner decision pending:** accept, block the host, or change the MediaPipe version.

## Phase 3, Task 4: detection benchmark (2026-12-10)

Sample: 855 seed hands drawn by class and size from a fixed 15% pool of split groups (seed 20261210); with the other hands in those images, 1,069 hands in 848 images from 378 split groups. Those groups (4,067 included hands) must not enter the future test set; the list is private in `data/processed/benchmark_groups.json`.

Matching: one-to-one, landmark box against annotated box, IoU at least 0.3 and at least half of the landmarks inside.

| Method | Matched | Success | Reweighted to dataset mix | Median ms per call |
|---|---|---|---|---|
| Full image | 822 | 76.9% | 86.5% | 37.3 |
| Full image, square padded | 817 | 76.4% | 86.2% | 38.1 |
| Tight crop* | 466 | 43.6% | 48.6% | 31.1 |
| Crop +25%* | 736 | 68.9% | 76.8% | 32.5 |
| Crop +50%* | 879 | 82.2% | 87.9% | 34.0 |

\* needs the dataset annotation, so it is not possible live. Sample results, not full-dataset results, and not gesture accuracy.

| Shorter box side | Hands | Full image | Crop +50% |
|---|---|---|---|
| under 20 px | 170 | 21.8% | 48.2% |
| 20 to under 32 px | 213 | 68.1% | 78.4% |
| 32 to under 48 px | 289 | 91.0% | 88.9% |
| 48 px and over | 397 | 95.0% | 94.0% |

- Of 247 full-image misses, a +50% crop recovered 109; 111 hands were missed by every one of the 8 methods.
- Square padding changed success by at most 1.5 points.
- The method ranking holds for IoU limits 0.1 to 0.4; at 0.5 the full image and +50% crop are level (67.9% and 67.5%).
- Failure photographs were not reviewed yet (object holding and lighting by eye are unassessed).
- **Recommendation, awaiting approval:** full-image IMAGE mode on the original image; no crop recovery in the main feature set.
- 145 tests passed. Run: `python scripts/benchmark_detection.py`, then `python scripts/report_benchmark.py`.

## Phase 3, Task 5: feature extraction and normalization (2026-12-10)

Full-image extraction strategy approved by the owner. Telemetry: see [privacy.md](privacy.md); dataset inference now runs without network access.

**Features (`features/normalization.py`, schema `wrist-palm-v1`):** x*W, y*H, z*W (z is [documented](https://developers.google.com/edge/api/mediapipe/swift/vision/Classes/NormalizedLandmark.html) as scaled like x); subtract the wrist; divide by the mean wrist-to-knuckle distance (landmarks 5, 9, 13, 17); flatten to 63 float32 values x0, y0, z0 ... z20. No rotation, no mirroring. Handedness is metadata.

**Pilot:** 152 benchmarked hands (151 images, 8 per label): 113 feature vectors, 39 not detected, outcomes identical to the benchmark for all 152. Left 56, Right 57. Private outputs: `data/processed/pilot_*`, `artifacts/results/features/`.

| Largest feature change per hand (palm units) | Median | p95 |
|---|---|---|
| Landmarks shifted and rescaled | 0 | 0 |
| Same image, square padded | 0.0001 | 0.055 |
| Same image, VIDEO instead of IMAGE (24 hands) | 0.128 | 0.651 |
| Aspect correction left out | 0.190 | 0.428 |

- **Inverted classes are back-of-hand views, not upside-down hands.** In all 43 detected stop, peace and two_up hands (plain and inverted), fingers pointed up and the index/pinky order flipped with the view. So a right-hand inverted gesture resembles a left-hand plain one in x and y. This corrects the earlier assumption.
- **Open question for training:** compare, on validation data only, (a) these 63 features, (b) mirroring left hands using MediaPipe handedness, (c) handedness as an extra feature.
- **VIDEO against IMAGE:** palm size differed by a median 4.5% (p95 14%) on repeated still frames. Check live accuracy against this.
- Scale references: mean of 4 knuckles and middle knuckle alone behaved alike; maximum distance varies with pose (class medians 1.37 to 2.22 palms).
- No claim is made about classification accuracy.

### Task 5 webcam privacy verification (2026-12-10)

Task 5 features approved by the owner. `scripts/hand_preview.py` now runs MediaPipe only in the no-network sandbox; details in [privacy.md](privacy.md). The camera cannot be opened inside the sandbox, so frames are piped to it.

90 s live run, 640x480: 1,335 frames, 0 failed reads, 0 inference failures, 302 valid and 0 invalid feature vectors.

| Measure (ms unless stated) | Mean | Median | p95 |
|---|---|---|---|
| Inference inside the worker | 37.9 | 37.1 | 56.3 |
| Pipe and serialization overhead | 2.9 | 2.7 | 4.6 |
| Detection plus drawing | 46.8 | 45.9 | 68.5 |

Processed 14.7 FPS. Earlier unisolated runs gave 20.9 and 27.4 FPS (median inference 33.8 and 18.2 ms). Scenes and laptop load differed, so the sandbox's own effect on inference is **not measured**; it looks slower and should be checked.

184 tests pass inside the sandbox (`python scripts/run_tests_isolated.py`). `test_realtime.py` runs in a separate process because loading the model from both real-model test files in one sandboxed process crashes (Windows 0xc0000008, cause unknown). **Pending:** owner's visual check of the sandboxed preview.

## Phase 3, Task 6: integration (2026-12-10)

- **Privacy:** MediaPipe now refuses to start outside the sandbox; the three dataset scripts moved to the sandboxed worker. A 40-image rerun matched the earlier benchmark in all 408 comparisons; the pilot again gave 113 vectors.
- **Test crash:** in the sandbox, replacing the process's error-stream handle between model sessions crashes MediaPipe (0xc0000008): 2 of 2 runs with the swap, none without in 20 cycles. pytest's default capture does this and crashed 1 of 2 runs. Fixed with `--capture=sys`; the two-process workaround is gone. That MediaPipe keeps the old handle is our inference.
- **Tests:** sandbox 194 passed, 2 skipped (outside-only checks); plain pytest 192 passed, 4 skipped (real-model).
- Feature files now carry a schema and an extraction fingerprint.

Synthetic benchmark (`scripts/benchmark_isolated.py`, noise frames without hands, 3 runs of 300 frames):

| Per frame, medians of the 3 runs (ms) | VIDEO | IMAGE |
|---|---|---|
| Inference in the worker | 16.3 / 21.1 / 17.4 | 18.0 / 17.0 / 17.0 |
| Pipe overhead | 1.7 / 2.2 / 2.6 | 2.3 / 2.3 / 2.2 |

Normalization: 0.028 ms per hand. Neither power-throttling settings nor idle gaps between frames changed inference clearly. The 36 ms for no-hand frames in the 90 s live run remains **unexplained**; this is not evidence that the sandbox caused the lower FPS.

**Handover:** [phase4_handover.md](phase4_handover.md). **Open:** supervisor approval of HaGRID, redistribution of models and derived data, physical check of the preview.

### Sandboxed preview run during Task 6 (2026-12-10, from the program's own statistics)

34.5 s, closed with the window button: 22.0 FPS, inference median 30.2 ms in the worker, pipe overhead median 2.1 ms, 262 / 153 / 305 timed frames with 0 / 1 / 2 hands, 793 valid feature vectors, 0 failures, network blocked, no worker process left. So the 14.7 FPS of the 90 s run is not a fixed property of the sandbox; speed varies between runs. **Visual checks (handedness, alignment, mirroring, numbering, Q/Esc, camera light) await the owner's confirmation.**

## Phase 3 approval (2026-12-10)

The owner reviewed and approved the Phase 3 implementation.

**Visual evidence, as described by the owner from a screenshot:** two hands detected, landmarks correctly placed and numbered 0 to 20 on both, skeletons visible, handedness labels shown, 18.2 processed FPS, 85.6 ms inference for that frame, 640x480.

**Program statistics (not visual checks):** the sandboxed preview with numbering was closed with the window button; network blocked, no worker process left.

**Physical checks not established:** that each label matches the correct physical hand, mirrored behaviour, zero-hand and one-hand screen states, responsiveness, Q and Esc in the sandboxed version, and the camera light turning off.

## Phase 4, Task 1: landmark extraction (2026-12-10)

`scripts/extract_landmarks.py`, branch `phase4-ml`. Full original images, IMAGE mode in the no-network sandbox, one-to-one matching, `wrist-palm-v1`. Private outputs in `data/processed/landmarks/`; `checkpoint.sqlite` is both checkpoint and ledger.

- **Pilot:** 300 benchmarked images; 385 of 385 outcomes equal to the benchmark and 40 feature vectors identical to the Task 5 pilot. Worker killed once (replaced), whole run killed once (resumed without duplicates).
- **Full run:** 31,832 images (31,532 after the pilot) in 57.1 minutes, 9.2 images/s, 0 restarts, 0 image errors.
- **Hands:** 38,883 recorded = 32,936 features + 5,947 not detected (3,786 no detection, 1,797 only another hand found, 364 poor overlap). 0 ambiguous, 0 invalid, 0 errors.
- **Rate (detection, not gesture accuracy):** 84.7% overall, 88.4% for gesture hands, 68.0% for `no_gesture`. By shorter box side: under 20 px 22.5%, 20 to 32 65.3%, 32 to 48 88.2%, 48 and over 95.7%.
- **Features:** 32,936 x 63 float32. Split groups with at least one feature: 7,705 of 7,969. The 378 benchmark groups stay excluded from any test partition (3,358 of their hands have features).
- The owner approved these results and asked for Task 2.

## Phase 4, Task 2: feature dataset analysis (2026-12-10)

`scripts/analyze_features.py` (read-only, no inference). Outputs, all private, in `artifacts/results/feature_analysis/`. The six extraction files hash the same before and after.

- **Integrity:** 32,936 x 63 float32; no NaN or infinity; no duplicate sample IDs or identical vectors; labels equal the manifest; features rebuilt exactly from the stored landmarks; ledger equals checkpoint; fingerprints equal the current code, model and settings.
- **Geometry:** wrist is exactly zero, palm size 1.0, largest absolute value 4.714.
- **Statistics (3,358 development hands, 372 benchmark groups only):** constant `x0 y0 z0`; no other feature with std under 0.01; 82 of 1,770 pairs with |r| >= 0.95 (highest `y3`/`y4`, 0.9966). Nothing removed.
- **Classes:** gesture largest/smallest 1.07 before, 1.17 after; `no_gesture` 3.99 then 3.07 times the mean gesture class. No balancing.
- **Retention:** 7,708 of 7,972 participants and 7,705 of 7,969 split groups keep at least one hand.
- **Handedness (predicted, not verified):** Right 17,430, Left 15,506; 4.1% of scores below 0.8.
- **Caveats:** the development groups were sampled with rare and small hands over-represented, so their statistics are not a random sample of the dataset. Detection survivors lean towards larger hands. The extraction saved no per-run network log; isolation rests on the fail-closed design, the pilot's netstat check and a later `verify_isolation.py` run.
- **Tests:** plain 212 passed, 4 skipped; sandbox 214 passed, 2 skipped; `pip check` clean.

## Phase 4, Task 3: group split (2026-12-10)

The owner approved Task 2. `scripts/make_splits.py` (config `configs/split.json`, seed 42); module `dataset/splits.py`. Private outputs: `data/processed/splits/` and `artifacts/results/splits/`.

- **Algorithm:** `greedy-group-stratification-v1`. The 378 benchmark groups go to training first; the others, largest first with hash-of-seed tie order, go to the partition they bring closest to its targets (annotated and usable hands per label, hand-size bands).

| | train | validation | test |
|---|---|---|---|
| Usable hands | 23,059 (70.0%) | 4,937 (15.0%) | 4,940 (15.0%) |
| Annotated hands | 27,214 | 5,834 | 5,835 |
| Failed extractions | 4,155 | 897 | 895 |
| Images | 22,277 | 4,776 | 4,779 |
| Participants | 5,683 | 1,141 | 1,148 |
| Split groups | 5,682 | 1,140 | 1,147 |

- **Checks:** no group, participant, image or sample in two partitions; no identical file across partitions; the one look-alike pair spanning two split groups is inside a single partition; all 19 labels in every part.
- **Frozen:** a second run (different hash seed) confirmed identical files; different inputs or settings are refused.
- **Test protection:** `splits.load_partition` gives only train and validation; `load_final_test` needs `confirm_final_evaluation=True`. This is a software guard, not access control.
- **Caveats:** unknown participant overlaps may remain, so evaluation is not guaranteed person-independent. Under 20 px, detection success differs by partition (train 20.5%, validation 24.3%, test 30.4%); training holds the benchmark groups.
- **Tests:** plain 220 passed, 4 skipped; sandbox 222 passed, 2 skipped; `pip check` clean. No inference and no training.

## Phase 4, Task 4: Random Forest baseline (2026-12-10)

The owner approved Task 3 and training on all 19 classes. Details and reproduction: [model.md](model.md).

- **Pilot:** 1,498 training hands, 10 trees, all 19 classes; fit, probabilities and reload checks passed.
- **Full:** 23,059 hands, 100 trees, 11.1 s, peak 249 MB, 253,214 nodes, depth 24 to 37, 54.8 MB file. Retraining reproduced identical probabilities. Training-set accuracy 1.000 is resubstitution only.
- **Sandbox finding:** `n_jobs` above 1 fails there (Joblib needs a named pipe); one test is skipped for this.
- **Tests:** plain 236 passed, 4 skipped; sandbox 237 passed, 3 skipped; `pip check` clean.
- **Validation and test accuracy have not been measured.**

## Phase 4, Task 5: baseline validation (2026-12-10)

The owner approved Task 4. `scripts/evaluate_baseline.py`; full results and hypotheses in [model.md](model.md). No training, tuning, inference by MediaPipe or test access.

- **Validation:** accuracy 0.9615, macro F1 0.9587 on 4,937 hands; detection-aware 0.814 of 5,834 annotated hands.
- **Loader tightened:** `splits` now streams only the requested rows from `features.npz`; training rows verified unchanged by retraining.
- **Tests:** plain 244 passed, 4 skipped; sandbox 245 passed, 3 skipped; `pip check` clean.

## Phase 4, Task 6: candidate experiments (2026-12-10)

The owner approved Task 5. Eight candidates; details in [model.md](model.md). E4 (geometry) and E5 (mirroring) were supported and combined in E8: accuracy 0.9747, macro F1 0.9725, 24.7 MB. **E8 is recommended and awaits approval.** The test set is unused and the baseline is unchanged. The baseline subgroup report with gesture-only counts is `baseline_subgroup_metrics_v2.csv`.

## Phase 4, Task 7: live gesture classification (2026-12-10)

The owner approved Task 6 and selected E8 (`random_forest_exp_e8_v1`, threshold 0.80) as the provisional production candidate. E4 and the baseline are kept as fallbacks; nothing switches automatically. No training, no test-set access, no robot control.

- **Added:** `models/recognizer.py`, `vision/{live_recognition,guided,netcheck}.py`, `scripts/{live_recognition,verify_live_recognition}.py`, `configs/live_recognition.json`.
- **Model pinned:** SHA-256, transform fingerprint, class order and tree count are checked before the camera opens.
- **Offline against live interface:** 4,937 validation and 2,315 training hands (every 10th training image), largest probability difference 0.0, no label or rejection mismatch. This uses stored landmarks, so it does not cover webcam or VIDEO-mode differences.
- **Webcam smoke run:** 25 s, 220 timed frames, only 16 with one hand and 6 with two. 10.7 processed FPS; total per frame median 64 ms, p95 178 ms. Network blocked, no worker connection in 3 checks, camera released, worker exit 0.
- **Replay of validation photographs (not a webcam):** 460 frames, 12.0 FPS without camera, total median 87 ms, p95 127 ms.
- **Targets not met:** 20 FPS and under 100 ms at p95. Details in [model.md](model.md).
- **Tests:** plain 272 passed, 4 skipped; sandbox 273 passed, 3 skipped; `pip check` clean.
- **Longer webcam run:** 292 s, 15.6 FPS, total median 49 ms, p95 113 ms; 2 handedness flips in 2,091 frame pairs; closed by key press; camera released.
- **Pending: the owner's guided physical test** (0 trials recorded so far). No live accuracy has been measured.

### Performance investigation (2026-12-10)

The owner reviewed and approved the live implementation; Task 7 stays open for the physical test and speed.

- **No guided trial results exist:** no trial file was saved and the one guided session recorded 0 trials. No live accuracy has been measured.
- **Fix:** the 100 trees are called directly instead of through scikit-learn's job machinery. Probabilities identical on 4,937 validation and 23,059 training hands. Forest median in the pipeline 18.2 to 1.7 ms.
- **Replay, six rounds, one hand:** 10.2 to 14.0 FPS, p95 175 to 117 ms (no classifier: 15.0 FPS).
- **Webcam after the change:** 20 s with no hand, 28.2 FPS; not yet run with hands.
- **Added:** `scripts/benchmark_live.py`, camera-read and window timers, processor and memory readings.
- **Tests:** plain 279 passed, 4 skipped; sandbox 280 passed, 3 skipped; `pip check` clean. Details in [model.md](model.md).

### Final physical verification attempt (2026-12-10)

- **No guided trial files exist**, so there is no live accuracy and no webcam speed with hands since the forest change. Task 7 stays open.
- Saving was checked with simulated key presses (output outside the project, then deleted): the real script saves confirmed trials.
- CPU confirmed from Windows and the registry: 11th Gen Intel Core i5-1135G7.
- Background capture measured as a prototype only: about 13 to 20% more FPS; not implemented. Details in [model.md](model.md).
