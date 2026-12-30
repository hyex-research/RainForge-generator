#!/usr/bin/env python
"""Verify completeness of an IMERG download tree and emit a summary.csv.

For every region/year/month directory under --root it checks:
  * the directory exists,
  * a manifest.json is present,
  * the number of downloaded .nc4 granules is > 0,
  * there are no 0-byte files,
  * (when a manifest is present) the file count matches the expected count.

Usage:
    python scripts/check_imerg_downloads.py --root data/imerg_raw
    python scripts/check_imerg_downloads.py --root data/imerg_raw --output summary.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
from pathlib import Path

# Status codes (most severe first when several apply).
STATUS_MISSING = "MISSING_DIR"
STATUS_NO_MANIFEST = "MISSING_MANIFEST"
STATUS_NO_FILES = "NO_FILES"
STATUS_ZERO_SIZE = "HAS_ZERO_SIZE_FILES"
STATUS_INCOMPLETE = "INCOMPLETE"
STATUS_OK = "OK"

log = logging.getLogger("check_imerg")


def _granule_files(month_dir: Path) -> list[Path]:
    return sorted(month_dir.glob("*.nc4"))


def check_month(month_dir: Path) -> dict:
    region = month_dir.parent.parent.name
    year = month_dir.parent.name
    month = month_dir.name

    row = {
        "region": region, "year": year, "month": month,
        "status": STATUS_OK, "num_files": 0, "num_zero_size_files": 0,
        "expected": "", "has_manifest": False, "note": "",
    }

    if not month_dir.is_dir():
        row["status"] = STATUS_MISSING
        return row

    files = _granule_files(month_dir)
    zero = [f for f in files if f.stat().st_size == 0]
    row["num_files"] = len(files)
    row["num_zero_size_files"] = len(zero)

    manifest = month_dir / "manifest.json"
    expected = None
    if manifest.exists():
        row["has_manifest"] = True
        try:
            data = json.loads(manifest.read_text(encoding="utf-8"))
            expected = int(data.get("number_of_files")) if data.get("number_of_files") else None
            row["expected"] = expected if expected is not None else ""
            if data.get("failed_files"):
                row["note"] = f"{len(data['failed_files'])} failed in manifest"
        except (json.JSONDecodeError, OSError, ValueError, TypeError) as exc:
            row["note"] = f"unreadable manifest: {exc}"

    # Determine status (don't overwrite a worse status with a milder one).
    if not row["has_manifest"]:
        row["status"] = STATUS_NO_MANIFEST
    if len(files) == 0:
        row["status"] = STATUS_NO_FILES
    elif zero:
        row["status"] = STATUS_ZERO_SIZE
    elif expected is not None and len(files) < expected:
        row["status"] = STATUS_INCOMPLETE
        row["note"] = (row["note"] + "; " if row["note"] else "") + \
            f"{len(files)}/{expected} granules"
    elif row["has_manifest"]:
        row["status"] = STATUS_OK

    return row


def iter_month_dirs(root: Path):
    for region_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        for year_dir in sorted(p for p in region_dir.iterdir() if p.is_dir()):
            for month_dir in sorted(p for p in year_dir.iterdir() if p.is_dir()):
                yield month_dir


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default="data/imerg_raw")
    p.add_argument("--output", default=None,
                   help="CSV path (default: <root>/summary.csv).")
    p.add_argument("--log-level", default="INFO",
                   choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    args = p.parse_args(argv)

    logging.basicConfig(level=getattr(logging, args.log_level),
                        format="%(levelname)-7s %(message)s")

    root = Path(args.root)
    if not root.is_dir():
        log.error("Root %s does not exist.", root)
        return 1

    out = Path(args.output) if args.output else root / "summary.csv"
    rows = [check_month(md) for md in iter_month_dirs(root)]

    fields = ["region", "year", "month", "status", "num_files",
              "num_zero_size_files", "expected", "has_manifest", "note"]
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    # Console summary.
    by_status: dict[str, int] = {}
    for r in rows:
        by_status[r["status"]] = by_status.get(r["status"], 0) + 1
    log.info("Checked %d month-dirs under %s. Summary -> %s", len(rows), root, out)
    for status, n in sorted(by_status.items()):
        level = logging.INFO if status == STATUS_OK else logging.WARNING
        log.log(level, "  %-20s %d", status, n)

    problems = [r for r in rows if r["status"] != STATUS_OK]
    if problems:
        log.warning("%d month-dirs need attention (see %s).", len(problems), out)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
