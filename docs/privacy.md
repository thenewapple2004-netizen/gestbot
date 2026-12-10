# Privacy: MediaPipe telemetry

## What happens

MediaPipe 0.10.35 sends usage metrics to Google. Its [terms](https://developers.google.com/edge/mediapipe/legal/tos) say input images are not sent, but metrics are, including general characteristics of processed media. The maintainers [offer no off switch](https://github.com/google-ai-edge/mediapipe/issues/6291#issuecomment-4896121772); they suggest building from source or blocking the host.

All runs before 2026-12-10 Task 5 (including Task 4's dataset benchmark and the webcam previews) were not isolated.

## Mitigation: MediaPipe runs without network access

The processes that run MediaPipe are started inside a Windows AppContainer with **no capabilities** (`vision/isolation.py`). Telemetry is **not disabled**: MediaPipe may still collect metrics, but Windows refuses to let the process send them.

### Sandbox configuration

- One per-user profile, `gestro.inference`; no administrator rights.
- Its private folder holds a copy of Python, the installed packages, project code, configs and the model. No permissions outside it were changed.
- The worker gets only its three standard handles. No camera, network or file capability.
- It processes nothing unless a test connection is refused with Windows error 10013.
- No firewall, DNS, hosts or network setting was changed.

### Data flow (live preview)

Camera -> app process (never loads MediaPipe) -> unnamed 1 MB pipe, raw frame in memory -> sandboxed worker (VIDEO mode) -> pipe, landmarks as JSON -> app process draws and normalizes. Frames are not written to files by the application (Windows may page memory to disk). If the worker fails, the app stops; there is no unrestricted fallback.

Dataset pilot: the parent passes encoded images through an automatically deleted temporary file.

### Camera access from inside the sandbox

Not possible with OpenCV: neither MSMF nor DirectShow opened the camera, with no capability and with the `webcam` capability. No capability was kept. Capturing outside and sending frames over pipes was chosen.

### Verification (development laptop, 2026-12-10)

- Hosts reachable outside the container were refused inside it; name lookup failed.
- 90 s live webcam run: network still refused at the end; 9 `netstat` checks showed no connection or endpoint owned by the worker; MediaPipe logged 2 failed uploads.
- The worker exited with code 0, no worker process remained, and the camera reopened.

Repeat with `python scripts/verify_isolation.py`; the live preview reports the same checks in `artifacts/results/hand_preview_stats.json`.

### Remove

`python scripts/verify_isolation.py --remove` deletes the profile and its folder. It is rebuilt on next use; rebuild it after upgrading packages.

## Enforcement

`HandLandmarker` refuses to start unless the process is an AppContainer with zero capabilities, so no script or test can run MediaPipe unrestricted by accident. There is no override. `verify_hand_landmarker.py`, `benchmark_detection.py` and `report_benchmark.py` now use the sandboxed worker. A plain `pytest` run skips the real-model tests.

## Limitations

- Telemetry is blocked, not disabled.
- Code that calls MediaPipe directly, bypassing `HandLandmarker`, would not be protected.
- `verify_environment.py` imports MediaPipe but creates no task.
- Windows only. No packet capture was made.
- Runs made before the sandbox existed were not isolated.
