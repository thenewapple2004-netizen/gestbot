"""Download and verify the pretrained model file."""

from __future__ import annotations

import hashlib
import http.client
import json
import os
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

from gesturecontrol.vision.config import ModelSpec

TIMEOUT_SECONDS = 60
CHUNK_BYTES = 256 * 1024


class ModelAssetError(Exception):
    """The model file is missing, wrong or could not be downloaded."""


def verify_model_bytes(data: bytes, spec: ModelSpec) -> None:
    if len(data) != spec.size_bytes:
        raise ModelAssetError(
            f"Invalid model file: expected {spec.size_bytes} bytes, found {len(data)}."
        )
    for algorithm, expected in (("sha256", spec.sha256), ("md5", spec.md5)):
        actual = hashlib.new(algorithm, data).hexdigest()
        if actual != expected:
            raise ModelAssetError(
                f"Invalid model file: {algorithm} is {actual}, expected {expected}."
            )


def read_verified_model(spec: ModelSpec) -> bytes:
    """Return the model bytes, only if the file on disk matches the specification."""
    if not spec.path.is_file():
        raise ModelAssetError(
            f"Model file not found: {spec.path}. Run: python scripts/download_hand_model.py"
        )
    data = spec.path.read_bytes()
    verify_model_bytes(data, spec)
    return data


def download_model(spec: ModelSpec) -> bool:
    """Make sure a valid model is on disk. Return True if it had to be downloaded.

    Data is written to a ".partial" file and renamed only after the size and
    checksums match, so an interrupted download is never mistaken for a model.
    An existing invalid file is replaced only by a verified one.
    """
    if spec.path.is_file():
        try:
            read_verified_model(spec)
            return False
        except ModelAssetError:
            pass
    if not spec.url.startswith("https://"):
        raise ModelAssetError("The model URL must use HTTPS.")

    spec.path.parent.mkdir(parents=True, exist_ok=True)
    partial = spec.path.with_name(spec.path.name + ".partial")
    try:
        with urllib.request.urlopen(spec.url, timeout=TIMEOUT_SECONDS) as response:
            with open(partial, "wb") as output:
                received = 0
                while chunk := response.read(CHUNK_BYTES):
                    received += len(chunk)
                    if received > spec.size_bytes:
                        raise ModelAssetError("The server sent more data than expected.")
                    output.write(chunk)
        verify_model_bytes(partial.read_bytes(), spec)
        os.replace(partial, spec.path)
    except (OSError, http.client.HTTPException) as error:  # includes URLError and timeouts
        raise ModelAssetError(f"Model download failed: {error}") from error
    finally:
        partial.unlink(missing_ok=True)

    record = {
        "source_url": spec.url,
        "version": spec.version,
        "size_bytes": spec.size_bytes,
        "sha256": spec.sha256,
        "downloaded_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    spec.path.with_suffix(".download.json").write_text(
        json.dumps(record, indent=2), encoding="utf-8"
    )
    return True
