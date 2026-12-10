# GestureControl AI

## Objective

A hand gesture recognition system that will let a person control a virtual robot with gestures captured by a laptop webcam. This is an academic graduation project.

## Architecture

Modular monolith, CPU only. Planned pipeline:

```
Webcam -> OpenCV -> MediaPipe hand detection -> 21 hand landmarks
       -> feature normalization -> classifier -> gesture command -> virtual robot
```

None of the pipeline is implemented yet.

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

## Current scope

Category 1, Phase 1: project foundation only. See [docs/progress.md](docs/progress.md).

## Known limitations

- No webcam capture, hand detection, dataset processing, model training or robot control yet.
- Tested target is Windows x64 only.
- Environment verification does not run hand detection, because that needs a model file and none is downloaded in this phase.
- Gesture classes and the dataset are not yet documented.

## Category 1 roadmap

1. Project foundation
2. Dataset acquisition and analysis
3. Computer vision and feature engineering
4. Baseline AI development and documentation
