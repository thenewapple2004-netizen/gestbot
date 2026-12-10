"""Run the whole test suite inside the no-network sandbox.

Some tests run real MediaPipe inference; here its metrics cannot be sent.
"""

from __future__ import annotations

import os
import shutil
import sys
import tempfile

from gesturecontrol.vision import isolation


def main() -> int:
    home = isolation.provision()
    project = home / "project"
    repository = isolation.REPOSITORY
    ignore = shutil.ignore_patterns("__pycache__", "same_person_links.json")
    for name in ("tests", "scripts"):
        shutil.rmtree(project / name, ignore_errors=True)
        shutil.copytree(repository / name, project / name, ignore=ignore)
    for name in ("pyproject.toml", ".gitignore", "README.md", "requirements.txt"):
        shutil.copy2(repository / name, project / name)
    for name in ("data/raw", "data/processed", "artifacts/models", "artifacts/results", "docs"):
        (project / name).mkdir(parents=True, exist_ok=True)  # empty: no data is copied
    with tempfile.TemporaryFile() as out, open(os.devnull, "rb") as nothing:
        process, _ = isolation.launch(
            ["-m", "pytest", str(project / "tests"), "-q", "-p", "no:cacheprovider",
             "--rootdir", str(project), "-c", str(project / "pyproject.toml"), *sys.argv[1:]],
            nothing.fileno(), out.fileno(), out.fileno())
        code = isolation.wait(process, 600)
        out.seek(0)
        text = out.read().decode(errors="replace")
    hidden = ("W0000", "E0000", "INFO:", "===", "wireless")
    for line in text.splitlines():
        if not line.startswith(hidden):
            print(line)
    return code


if __name__ == "__main__":
    sys.exit(main())
