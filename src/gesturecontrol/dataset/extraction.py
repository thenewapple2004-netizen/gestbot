"""Safe, all-or-nothing extraction of a dataset ZIP archive.

Files are first written to a hidden staging folder next to the destination.
The staging folder is renamed to the destination only after every file has
been extracted and checked, so the destination is never half-filled.
The archive is opened read-only and is never changed.
"""

from __future__ import annotations

import re
import shutil
import stat
import time
import zipfile
import zlib
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

DEFAULT_BUFFER_BYTES = 2 * 1024**3
CHUNK_BYTES = 1024 * 1024
CLUSTER_BYTES = 4096  # allowance for the disk space each file wastes
MAX_WINDOWS_PATH = 259

_FORBIDDEN_CHARACTERS = re.compile(r'[<>:"|?*\\\x00-\x1f]')
_RESERVED_NAMES = re.compile(
    r"(con|prn|aux|nul|conin\$|conout\$|com[1-9¹²³]|lpt[1-9¹²³]) *(\..*)?",
    re.IGNORECASE,
)

ProgressCallback = Callable[[int, int], None]


class ExtractionError(Exception):
    """Extraction was refused or failed. The message explains why."""


@dataclass(frozen=True)
class ExtractionPlan:
    file_count: int
    total_bytes: int
    required_bytes: int
    free_bytes: int


def staging_path(destination: Path) -> Path:
    return destination.with_name(f".{destination.name}.partial")


def _entry_parts(info: zipfile.ZipInfo) -> list[str]:
    """Split an entry name into folder and file names, rejecting unsafe ones."""
    name = info.orig_filename
    parts = name.removesuffix("/").split("/")
    for part in parts:
        if (
            part in ("", ".", "..")
            or _FORBIDDEN_CHARACTERS.search(part)
            or _RESERVED_NAMES.fullmatch(part)
            or part.endswith((" ", "."))
        ):
            raise ExtractionError(f"Unsafe path in archive: {name!r}")
    if stat.S_ISLNK(info.external_attr >> 16):
        raise ExtractionError(f"Symbolic link in archive: {name!r}")
    if info.flag_bits & 0x1:
        raise ExtractionError(f"Encrypted entry in archive: {name!r}")
    return parts


def validate_entries(infos: list[zipfile.ZipInfo]) -> list[tuple[zipfile.ZipInfo, list[str]]]:
    """Check all entries before writing anything. Return the file entries."""
    seen: dict[str, tuple[str, bool]] = {}  # lowercase path -> (spelling, is_dir)
    files = []
    for info in infos:
        parts = _entry_parts(info)
        for depth in range(1, len(parts) + 1):
            path = "/".join(parts[:depth])
            is_dir = depth < len(parts) or info.is_dir()
            key = path.casefold()  # Windows ignores upper/lower case
            if key not in seen:
                seen[key] = (path, is_dir)
            elif seen[key] != (path, is_dir) or not is_dir:
                raise ExtractionError(f"Conflicting paths in archive: {info.orig_filename!r}")
        if not info.is_dir():
            files.append((info, parts))
    return files


def _open_archive(archive: Path) -> zipfile.ZipFile:
    if not archive.is_file():
        raise ExtractionError(f"Archive not found: {archive}")
    try:
        return zipfile.ZipFile(archive)
    except (zipfile.BadZipFile, OSError) as error:
        raise ExtractionError(f"Not a readable ZIP archive: {archive} ({error})") from error


def _check(
    zip_file: zipfile.ZipFile, destination: Path, buffer_bytes: int
) -> tuple[ExtractionPlan, list[tuple[zipfile.ZipInfo, list[str]]]]:
    """Run every check that can be made before writing."""
    if destination.exists():
        raise ExtractionError(
            f"Destination already exists: {destination}. Nothing was overwritten."
        )
    staging = staging_path(destination)
    if staging.exists():
        raise ExtractionError(
            f"Leftover from an interrupted run: {staging}. "
            "Make sure no extraction is running, then use --clean-partial."
        )

    files = validate_entries(zip_file.infolist())
    if not files:
        raise ExtractionError("The archive contains no files.")
    longest = max(len("/".join(parts)) for _, parts in files)
    if len(str(staging)) + 1 + longest > MAX_WINDOWS_PATH:
        raise ExtractionError("Extracted paths would exceed the Windows path length limit.")

    total = sum(info.file_size for info, _ in files)
    required = total + len(files) * CLUSTER_BYTES + buffer_bytes
    existing = next(folder for folder in destination.parents if folder.exists())
    free = shutil.disk_usage(existing).free
    plan = ExtractionPlan(len(files), total, required, free)
    if free < required:
        raise ExtractionError(
            f"Not enough disk space: {required / 1024**3:.2f} GiB required "
            f"(including buffer), {free / 1024**3:.2f} GiB free."
        )
    return plan, files


def plan_extraction(
    archive: Path, destination: Path, buffer_bytes: int = DEFAULT_BUFFER_BYTES
) -> ExtractionPlan:
    """Dry run: perform all pre-checks without writing anything."""
    with _open_archive(archive) as zip_file:
        plan, _ = _check(zip_file, destination.resolve(), buffer_bytes)
    return plan


def verify_extraction(folder: Path, expected_files: int, expected_bytes: int) -> None:
    """Compare what is on disk with what the archive says it contains."""
    sizes = [path.stat().st_size for path in folder.rglob("*") if path.is_file()]
    if len(sizes) != expected_files or sum(sizes) != expected_bytes:
        raise ExtractionError(
            f"Verification failed: expected {expected_files} files / {expected_bytes} bytes, "
            f"found {len(sizes)} files / {sum(sizes)} bytes."
        )


def _rename_with_retry(source: Path, target: Path, attempts: int = 5) -> None:
    # Antivirus scanners can briefly lock freshly written files on Windows.
    for attempt in range(1, attempts + 1):
        try:
            source.rename(target)
            return
        except PermissionError:
            if attempt == attempts:
                raise
            time.sleep(attempt)


def extract_archive(
    archive: Path,
    destination: Path,
    buffer_bytes: int = DEFAULT_BUFFER_BYTES,
    progress: ProgressCallback | None = None,
) -> ExtractionPlan:
    """Extract the archive into a destination folder that does not exist yet."""
    destination = destination.resolve()
    with _open_archive(archive) as zip_file:
        plan, files = _check(zip_file, destination, buffer_bytes)
        staging = staging_path(destination)
        destination.parent.mkdir(parents=True, exist_ok=True)
        staging.mkdir()  # fails if another run created it in the meantime
        try:
            for number, (info, parts) in enumerate(files, start=1):
                target = staging.joinpath(*parts)
                target.parent.mkdir(parents=True, exist_ok=True)
                # Copy in small chunks. zipfile checks the CRC at the end of each file.
                with zip_file.open(info) as source, open(target, "xb") as output:
                    shutil.copyfileobj(source, output, CHUNK_BYTES)
                if progress:
                    progress(number, plan.file_count)
            verify_extraction(staging, plan.file_count, plan.total_bytes)
            _rename_with_retry(staging, destination)
        except BaseException as error:  # includes Ctrl+C
            shutil.rmtree(staging, ignore_errors=True)
            if isinstance(error, (OSError, zipfile.BadZipFile, zlib.error, NotImplementedError, EOFError)):
                raise ExtractionError(f"Extraction failed: {error}") from error
            raise
    return plan
