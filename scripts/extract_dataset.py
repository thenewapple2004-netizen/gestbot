"""Extract the HaGRID sample archive into data/raw/hagrid/."""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

from gesturecontrol.dataset.extraction import (
    ExtractionError,
    extract_archive,
    plan_extraction,
    staging_path,
)

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"


def show_progress(done: int, total: int) -> None:
    if done % 500 == 0 or done == total:
        print(f"\r  {done}/{total} files ({done / total:.0%})", end="", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=RAW / "hagrid-sample-30k-384p.zip")
    parser.add_argument("--destination", type=Path, default=RAW / "hagrid")
    parser.add_argument("--buffer-gb", type=float, default=2.0, help="free space to keep, in GiB")
    parser.add_argument("--dry-run", action="store_true", help="check only, write nothing")
    parser.add_argument(
        "--clean-partial", action="store_true", help="delete the leftover of an interrupted run"
    )
    args = parser.parse_args()
    buffer_bytes = int(args.buffer_gb * 1024**3)

    try:
        if args.clean_partial:
            leftover = staging_path(args.destination.resolve())
            if leftover.exists():
                print(f"Deleting {leftover}")
                shutil.rmtree(leftover)
            else:
                print("No leftover folder found.")
            return 0

        plan = plan_extraction(args.archive, args.destination, buffer_bytes)
        print(f"Archive:      {args.archive}")
        print(f"Destination:  {args.destination}")
        print(f"Files:        {plan.file_count}")
        print(f"Uncompressed: {plan.total_bytes / 1024**3:.2f} GiB")
        print(f"Required:     {plan.required_bytes / 1024**3:.2f} GiB (with buffer)")
        print(f"Free:         {plan.free_bytes / 1024**3:.2f} GiB")
        if args.dry_run:
            print("Dry run passed. Nothing was written.")
            return 0

        print("Extracting...")
        extract_archive(args.archive, args.destination, buffer_bytes, show_progress)
        print(f"\nDone. Verified {plan.file_count} files, {plan.total_bytes} bytes.")
        return 0
    except ExtractionError as error:
        print(f"\nERROR: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nCancelled. The partial folder was removed.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())
