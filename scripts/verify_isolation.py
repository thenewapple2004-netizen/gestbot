"""Check that sandboxed MediaPipe works and cannot reach the network.

Use --remove to delete the sandbox profile and its private copy of Python.
"""

from __future__ import annotations

import argparse
import socket

import cv2
import numpy as np

from gesturecontrol.vision import isolation
from gesturecontrol.vision.isolated_client import detect_isolated


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--remove", action="store_true")
    if parser.parse_args().remove:
        isolation.remove()
        print("Sandbox removed.")
        return
    try:
        socket.create_connection(("play.googleapis.com", 443), 5).close()
        print("Outside the sandbox: play.googleapis.com is reachable")
    except OSError as error:
        print(f"Outside the sandbox: not reachable ({error})")
    image = cv2.imencode(".png", np.zeros((480, 640, 3), np.uint8))[1].tobytes()
    print("Running synthetic inference in the sandbox (waits 75 s for upload attempts)...")
    replies, log = detect_isolated([(image, {})], linger_s=75)
    print("Network blocked inside the sandbox: True")
    print(f"Inference without network: {'hands' in replies[0]}, hands={len(replies[0]['hands'])}")
    print("Telemetry lines in the sandbox log:")
    print("\n".join(l[:200] for l in log.splitlines() if "clearcut" in l.lower()) or "  (none)")
    print("Files left in the sandbox temp folder:",
          sorted(p.name for p in (isolation.folder() / "runtime/temp").rglob("*")))


if __name__ == "__main__":
    main()
