"""Tests for safe archive extraction, using tiny temporary ZIP files."""

import shutil
import zipfile
from collections import namedtuple

import pytest

from gesturecontrol.dataset.extraction import (
    ExtractionError,
    extract_archive,
    staging_path,
    verify_extraction,
)

FILES = {"top/images/a.jpg": b"aaaa", "top/images/b.jpg": b"bb", "top/labels.json": b"{}"}


def make_zip(path, files):
    with zipfile.ZipFile(path, "w") as zip_file:
        for name, data in files.items():
            zip_file.writestr(name, data)
    return path


def extract(archive, destination):
    # No safety buffer, so the tests do not depend on the machine's free space.
    return extract_archive(archive, destination, buffer_bytes=0)


def assert_nothing_written(destination):
    assert not destination.exists()
    assert not staging_path(destination).exists()


def test_successful_extraction(tmp_path):
    archive = make_zip(tmp_path / "data.zip", FILES)
    original = archive.read_bytes()
    destination = tmp_path / "out"

    result = extract(archive, destination)

    assert result.file_count == 3
    assert result.total_bytes == 8
    for name, data in FILES.items():
        assert (destination / name).read_bytes() == data
    assert not staging_path(destination).exists()
    assert archive.read_bytes() == original


@pytest.mark.parametrize(
    "name",
    ["../evil.txt", "a/../../evil.txt", "/absolute.txt", "C:/evil.txt", "a/CON.txt", "a/name.", "a//b"],
)
def test_unsafe_path_is_rejected(tmp_path, name):
    archive = make_zip(tmp_path / "data.zip", {"ok.txt": b"ok", name: b"bad"})
    destination = tmp_path / "out"

    with pytest.raises(ExtractionError, match="Unsafe path"):
        extract(archive, destination)

    assert_nothing_written(destination)


@pytest.mark.parametrize("names", [("a/x.txt", "a/X.txt"), ("a/x.txt", "A/y.txt"), ("a", "a/b")])
def test_conflicting_paths_are_rejected(tmp_path, names):
    archive = make_zip(tmp_path / "data.zip", {name: b"1" for name in names})

    with pytest.raises(ExtractionError, match="Conflicting"):
        extract(archive, tmp_path / "out")

    assert_nothing_written(tmp_path / "out")


def test_existing_destination_is_not_overwritten(tmp_path):
    archive = make_zip(tmp_path / "data.zip", FILES)
    destination = tmp_path / "out"
    destination.mkdir()
    (destination / "keep.txt").write_text("mine")

    with pytest.raises(ExtractionError, match="already exists"):
        extract(archive, destination)

    assert [path.name for path in destination.iterdir()] == ["keep.txt"]


def test_leftover_partial_folder_blocks_extraction(tmp_path):
    archive = make_zip(tmp_path / "data.zip", FILES)
    staging_path(tmp_path / "out").mkdir()

    with pytest.raises(ExtractionError, match="interrupted"):
        extract(archive, tmp_path / "out")


def test_invalid_archive_is_rejected(tmp_path):
    archive = tmp_path / "data.zip"
    archive.write_bytes(b"this is not a zip file")

    with pytest.raises(ExtractionError, match="Not a readable ZIP"):
        extract(archive, tmp_path / "out")

    assert_nothing_written(tmp_path / "out")


def test_corrupted_file_content_is_cleaned_up(tmp_path):
    archive = make_zip(tmp_path / "data.zip", {"a.txt": b"fine", "b.txt": b"ORIGINAL"})
    archive.write_bytes(archive.read_bytes().replace(b"ORIGINAL", b"DAMAGED!"))

    with pytest.raises(ExtractionError, match="CRC"):
        extract(archive, tmp_path / "out")

    assert_nothing_written(tmp_path / "out")


def test_insufficient_disk_space(tmp_path, monkeypatch):
    archive = make_zip(tmp_path / "data.zip", FILES)
    usage = namedtuple("usage", "total used free")
    monkeypatch.setattr(shutil, "disk_usage", lambda path: usage(100, 100, 0))

    with pytest.raises(ExtractionError, match="Not enough disk space"):
        extract(archive, tmp_path / "out")

    assert_nothing_written(tmp_path / "out")


def test_file_count_verification(tmp_path):
    destination = tmp_path / "out"
    extract(make_zip(tmp_path / "data.zip", FILES), destination)
    verify_extraction(destination, expected_files=3, expected_bytes=8)

    (destination / "top" / "images" / "b.jpg").unlink()

    with pytest.raises(ExtractionError, match="Verification failed"):
        verify_extraction(destination, expected_files=3, expected_bytes=8)
