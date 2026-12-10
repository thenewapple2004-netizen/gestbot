"""Download the official MediaPipe Hand Landmarker model, if it is not already valid."""

from __future__ import annotations

import sys

from gesturecontrol.vision.config import load_config
from gesturecontrol.vision.model_assets import ModelAssetError, download_model


def main() -> int:
    spec, _ = load_config()
    try:
        downloaded = download_model(spec)
    except ModelAssetError as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    print("Downloaded and verified." if downloaded else "Valid model already present; not downloaded.")
    print(f"Model:   {spec.name}, version {spec.version} ({spec.license})")
    print(f"Source:  {spec.url}")
    print(f"File:    {spec.path}")
    print(f"Size:    {spec.path.stat().st_size} bytes")
    print(f"SHA-256: {spec.sha256}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
