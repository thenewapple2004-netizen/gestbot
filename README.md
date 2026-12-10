# GestureControl AI

## Objective

A hand gesture recognition system that will let a person control a virtual robot with gestures captured by a laptop webcam. This is an academic graduation project.

## Architecture

Modular monolith, CPU only. Planned pipeline:

```
Webcam -> OpenCV -> MediaPipe hand detection -> 21 hand landmarks
       -> feature normalization -> classifier -> gesture command -> virtual robot
```

The dataset has been prepared, and hand landmark detection on still images and live webcam video works. A Random Forest classifies 18 gestures and `no_gesture`, offline and from the webcam. Robot control does not exist yet.

## Technology stack

| Purpose | Tool |
|---|---|
| Language | Python 3.11 (venv) |
| Camera and image processing | OpenCV |
| Hand detection | MediaPipe Tasks Hand Landmarker |
| Numerics and data analysis | NumPy, Pandas |
| Baseline classifier | Scikit-learn Random Forest |
| Plots | Matplotlib |
| Model serialization | Joblib |
| Testing | Pytest |

## Folder structure

| Path | Responsibility |
|---|---|
| `src/gesturecontrol/vision/` | Webcam capture and hand landmark detection |
| `src/gesturecontrol/features/` | Landmark normalization and feature extraction, shared by training and inference |
| `src/gesturecontrol/dataset/` | Dataset loading, validation and analysis |
| `src/gesturecontrol/models/` | Classifier training and inference code |
| `src/gesturecontrol/evaluation/` | Metrics and evaluation plots |
| `src/gesturecontrol/utils/` | Small shared helpers |
| `data/raw/` | Original dataset, never modified, not in Git |
| `data/processed/` | Derived features, not in Git |
| `artifacts/models/` | Trained model files, not in Git |
| `artifacts/results/` | Metrics, figures and experiment output, not in Git |
| `configs/` | Experiment and runtime settings |
| `scripts/` | Command-line entry points |
| `tests/` | Pytest tests |
| `docs/` | Progress tracking and project notes |

## Setup (Windows, PowerShell)

Run all commands from the repository root.

### 1. Install Python 3.11

```powershell
winget install --id Python.Python.3.11 --exact
```

Open a new terminal afterwards. 3.11.9 is the last 3.11 release with an official Windows installer; later 3.11 security releases are source only.

### 2. Create and activate the virtual environment

```powershell
py -3.11 -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
.\.venv\Scripts\Activate.ps1
```

The execution policy change applies to the current terminal only.

### 3. Install dependencies

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
```

### 4. Verify

```powershell
python scripts/verify_environment.py
python -m pip check
python -m pytest
```

### 5. Record exact versions

After verification passes:

```powershell
python -m pip freeze --exclude-editable | Set-Content -Encoding ascii requirements.lock.txt
```

To reproduce that environment on another Windows x64 machine, install from `requirements.lock.txt` instead of `requirements.txt`, then run `python -m pip install -e . --no-deps`.

## Dependency strategy

- `requirements.txt` pins the direct dependencies. pip resolves the transitive ones (for example SciPy, Pillow, absl-py, flatbuffers, sounddevice).
- `requirements.lock.txt` records everything actually installed.
- `opencv-contrib-python` is the only OpenCV package. Installing a second OpenCV distribution breaks `cv2`.

## Hand landmark model

```powershell
python scripts/download_hand_model.py
python scripts/verify_hand_landmarker.py
```

The first downloads the pretrained MediaPipe model (Apache-2.0, about 7.8 MB) and verifies its checksum. The second is a small smoke test that needs the dataset. Settings are in `configs/hand_landmarker.json`; details in [docs/model_assets.md](docs/model_assets.md).

## Webcam preview

```powershell
python scripts/webcam_preview.py          # Q or Esc to quit
python scripts/webcam_smoke.py            # 5 s capture check per backend, no window
```

Settings are in `configs/webcam.json` (camera 0, 640x480, 30 FPS requested, `msmf` backend, mirrored display). Options such as `--camera`, `--backend dshow`, `--no-mirror` and `--max-seconds 10` override them. Nothing is recorded or sent. Mirroring affects the display only.

Measured on the development laptop (2026-12-10), capture only, no recognition:

| Backend | Open time | Reported FPS | Measured FPS |
|---|---|---|---|
| `msmf` | about 1.0 s | 30 | 29.9 |
| `dshow` | 2.5 to 3.0 s | 30 | 10.0 |

### Camera troubleshooting (Windows)

- Close other applications that use the camera (Teams, Zoom, browser tabs).
- Settings > Privacy & security > Camera: allow camera access, including for desktop apps.
- Check the privacy shutter or camera function key.
- Try another backend (`--backend msmf`, `dshow` or `auto`) or index (`--camera 1`).
- Low frame rate: check the backend first; poor light can also lower it.

## Live hand detection

```powershell
python scripts/hand_preview.py               # Q, Esc or close the window
python scripts/hand_preview.py --numbers     # also number the 21 landmarks
python scripts/hand_preview.py --max-seconds 30
```

Detects up to two hands (MediaPipe VIDEO mode, CPU) and draws their skeletons. Timing statistics are written to `artifacts/results/hand_preview_stats.json`; no images are saved. Settings: `configs/webcam.json`, `configs/hand_landmarker.json`, `configs/hand_preview.json`. The score shown is MediaPipe's left/right (handedness) score, not detection or gesture confidence.

Measured on the development laptop (2026-12-10, 640x480, one 30 s run, first 30 frames excluded):

| Measure | Value |
|---|---|
| Raw camera capture | 30.1 FPS |
| Processed pipeline | 20.9 FPS |
| Inference mean / median / 95th percentile | 34.6 / 33.8 / 48.7 ms |
| Median inference with 0 / 1 / 2 hands | 23.3 / 40.2 / 31.8 ms |
| Failed reads / inference failures | 0 / 0 |

Known limitations: not every camera frame is processed; MediaPipe warns about non-square images (see `docs/progress.md`).

**Privacy note:** the app saves no images, but MediaPipe itself sends usage metrics to Google. The live preview runs MediaPipe in a Windows sandbox with no network access; some offline scripts do not yet (see `docs/privacy.md`).

## Live gesture recognition

```powershell
python scripts/live_recognition.py            # free preview; Q or Esc to quit
python scripts/live_recognition.py --test     # guided trials that you confirm
python scripts/live_recognition.py --test --hands right --only like fist palm
```

Uses the provisional model `random_forest_exp_e8_v1` (configured in `configs/live_recognition.json`; the model file is private and not in Git). A top score below 0.80 is shown as `Uncertain`. Scores are not calibrated. In the guided test, SPACE starts a trial after a 3 s countdown, S skips it, then Y keeps the result, N excludes it, R repeats it. Only numbers and labels are saved, in `artifacts/results/live/`. Run it plugged in with other applications closed. Details and measured speed: [docs/model.md](docs/model.md).

## Tests

```powershell
python scripts/run_tests_isolated.py   # all tests, MediaPipe offline
python -m pytest                       # real-model tests are skipped
```

## Features

```powershell
python scripts/verify_isolation.py   # sandboxed MediaPipe has no network
python scripts/pilot_features.py     # 63-value features for a pilot sample
```

## Detection benchmark

```powershell
python scripts/benchmark_detection.py   # about 6 minutes on the development laptop
python scripts/report_benchmark.py      # charts and report
```

Outputs go to `artifacts/results/detection_benchmark/` (private: includes dataset photographs). Results are summarised in `docs/progress.md`.

## Dataset

HaGRID Sample 30K (384p), a subset of HaGRID v1. Full details, licence and citations: [docs/dataset.md](docs/dataset.md).

- 31,832 usable images, 38,883 annotated hands, 18 gestures plus `no_gesture`, 7,969 split groups.
- The licence is a custom attribution/share-alike licence, **not** a Creative Commons licence. Images and annotations are not part of this repository.
- Supervisor approval of HaGRID in place of an IEEE DataPort dataset is pending.

With the ZIP in `data/raw/`, run `python scripts/extract_dataset.py`, then `analyze_dataset.py`, `assess_quality.py` and `visualize_dataset.py` from `scripts/`. `assess_quality.py` also needs the private file `configs/same_person_links.json`, which is not in Git.

## Current scope

Category 1: Phases 1 to 3, and Phase 4 up to live classification. See [docs/progress.md](docs/progress.md), [docs/privacy.md](docs/privacy.md) and the [Phase 4 handover](docs/phase4_handover.md). Supervisor approval of the dataset and the licence status of trained models and derived data are unresolved.

## Known limitations

- Validation accuracy of the provisional model is 97.47% on dataset images. The test set is unused and **live accuracy has not been measured**.
- Live speed with hands has been below the 20 FPS target (about 14 FPS in the replay benchmark); MediaPipe is the main cost.
- No robot control or web interface yet.
- Tested target is Windows x64 only.
- Environment verification does not run hand detection; use `scripts/verify_hand_landmarker.py` for that.
- MediaPipe runs only inside the Windows sandbox; the first run copies Python and packages into it.
- Many dataset hands are very small, and participant independence cannot be guaranteed.

## Category 1 roadmap

1. Project foundation (done)
2. Dataset acquisition and analysis (done, supervisor approval pending)
3. Computer vision and feature engineering (approved; some physical checks open, see docs/progress.md)
4. Baseline AI development and documentation (in progress)
