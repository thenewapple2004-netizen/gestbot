"""Runs INSIDE the AppContainer: images on stdin, landmarks as JSON lines on stdout.

Each request is one JSON line {"size": n, "square": bool, "video_repeat": k}
followed by n bytes of an encoded image.

With the arguments "stream VIDEO" or "stream IMAGE" it serves one frame at a time: each request is one JSON line
{"width": w, "height": h, "timestamp_ms": t} (no timestamp for IMAGE) followed by w*h*3 raw BGR bytes,
or {"probe": true} to test the network block again. Frames stay in memory.
"""

from __future__ import annotations

import dataclasses
import json
import socket
import sys
import time


def network_blocked() -> bool:
    """True only when Windows itself refuses the connection (WSAEACCES)."""
    try:
        socket.create_connection(("1.1.1.1", 443), 5).close()
    except OSError as error:
        return getattr(error, "winerror", None) == 10013
    return False


def describe(hands) -> list[dict]:
    return [{"handedness": h.handedness, "score": h.handedness_score,
             "landmarks": h.landmarks.tolist(),
             "world": None if h.world_landmarks is None else h.world_landmarks.tolist()}
            for h in hands]


def serve_frames(detector, source, send) -> None:
    """Answer frame requests until the other side closes the pipe."""
    import numpy as np

    while line := source.readline():
        request = json.loads(line)
        if request.get("probe"):
            send({"network_blocked": network_blocked()})
            continue
        width, height = request["width"], request["height"]
        data = source.read(width * height * 3)
        if len(data) != width * height * 3:
            return  # the sender stopped in the middle of a frame
        try:
            image = np.frombuffer(data, np.uint8).reshape(height, width, 3)
            start = time.perf_counter()
            if "timestamp_ms" in request:
                hands = detector.detect_for_video(image, request["timestamp_ms"])
            else:
                hands = detector.detect(image)
            reply = {"ms": (time.perf_counter() - start) * 1000, "hands": describe(hands)}
        except Exception as error:  # reported to the caller per frame
            reply = {"error": f"{type(error).__name__}: {error}"}
        send(reply)


def main() -> int:
    if not network_blocked():
        print(json.dumps({"error": "network is not blocked; nothing was processed"}))
        return 2

    import cv2
    import numpy as np

    from gesturecontrol.evaluation.geometry import square_pad
    from gesturecontrol.vision.config import load_config
    from gesturecontrol.vision.hand_landmarker import HandLandmarker

    def send(reply):
        print(json.dumps(reply), flush=True)

    streaming = sys.argv[1:2] == ["stream"]
    mode = sys.argv[2] if streaming else "IMAGE"
    spec, options = load_config()
    detector = HandLandmarker(spec, dataclasses.replace(options, running_mode=mode))
    send({"ready": True, "network_blocked": True, "running_mode": mode})
    if streaming:
        serve_frames(detector, sys.stdin.buffer, send)
        detector.close()
        return 0
    while line := sys.stdin.buffer.readline():
        request = json.loads(line)
        data = sys.stdin.buffer.read(request["size"])
        try:
            image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            if image is not None and request.get("square"):
                image, _ = square_pad(image)
            if request.get("video_repeat"):
                video = dataclasses.replace(options, running_mode="VIDEO")
                with HandLandmarker(spec, video) as tracker:
                    for frame in range(request["video_repeat"]):
                        hands = tracker.detect_for_video(image, 33 * (frame + 1))
            else:
                hands = detector.detect(image)
            reply = {"width": image.shape[1], "height": image.shape[0],
                     "hands": describe(hands)}
        except Exception as error:  # reported to the caller per image
            reply = {"error": f"{type(error).__name__}: {error}"}
        print(json.dumps(reply), flush=True)
    detector.close()
    time.sleep(float(sys.argv[1]) if len(sys.argv) > 1 else 0)  # lets uploads be attempted
    return 0


if __name__ == "__main__":
    sys.exit(main())
