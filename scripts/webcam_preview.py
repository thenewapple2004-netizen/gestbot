"""Show a live webcam preview. Nothing is recorded or sent anywhere."""

from __future__ import annotations

import argparse
import sys

from gesturecontrol.vision.camera import BACKENDS, Camera, CameraError, load_camera_settings
from gesturecontrol.vision.preview import PreviewError, run_preview


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, dest="camera_index")
    parser.add_argument("--backend", choices=sorted(BACKENDS))
    parser.add_argument("--width", type=int)
    parser.add_argument("--height", type=int)
    parser.add_argument("--fps", type=int)
    parser.add_argument("--mirror", action=argparse.BooleanOptionalAction, dest="mirror_preview")
    parser.add_argument("--max-seconds", type=float, help="close automatically after this long")
    args = vars(parser.parse_args())
    max_seconds = args.pop("max_seconds")

    try:
        with Camera(load_camera_settings(**args)) as camera:
            for warning in camera.warnings:
                print(f"WARNING: {warning}")
            print(f"Camera opened in {camera.open_seconds:.2f} s: {camera.reported_properties()}")
            print("Press Q or Esc in the preview window to quit.")
            result = run_preview(camera, max_seconds)
            print(f"Closed ({result['exit_reason']}): {result['frames_shown']} frames, "
                  f"average loop {result['loop_fps_average']:.1f} FPS, "
                  f"{camera.failed_reads} failed reads.")
    except (CameraError, PreviewError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
