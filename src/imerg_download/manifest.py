"""Per-month manifest read/write helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

from .config import REGIONS, PRODUCT


def month_dir(root: Path | str, region: str, year: int, month: int) -> Path:
    return Path(root) / region / f"{year:04d}" / f"{month:02d}"


def manifest_path(root: Path | str, region: str, year: int, month: int) -> Path:
    return month_dir(root, region, year, month) / "manifest.json"


def write_manifest(
    root: Path | str,
    region: str,
    year: int,
    month: int,
    *,
    number_of_files: int,
    downloaded_files: Sequence[str],
    failed_files: Sequence[str],
    start_time: str,
    end_time: str,
    created_at: str,
) -> Path:
    """Write ``manifest.json`` for one region/year/month and return its path.

    ``created_at`` is passed in by the caller (the workflow runtime forbids
    wall-clock calls inside library code; the CLI stamps real timestamps).
    """

    reg = REGIONS[region]
    payload = {
        "region": region,
        "year": year,
        "month": month,
        "bbox": {
            "west": reg.west,
            "south": reg.south,
            "east": reg.east,
            "north": reg.north,
            "order": "W,S,E,N",
            "gesdisc_bbox_order": "S,W,N,E",
        },
        "variable": PRODUCT.variables,
        "product": {
            "short_name": PRODUCT.short_name,
            "dataset_version": PRODUCT.dataset_version,
            "version_letter": PRODUCT.version_letter,
        },
        "units": "mm/hr (half-hourly precipitation rate)",
        "start_time": start_time,
        "end_time": end_time,
        "number_of_files": number_of_files,
        "n_downloaded": len(downloaded_files),
        "n_failed": len(failed_files),
        "downloaded_files": sorted(downloaded_files),
        "failed_files": sorted(failed_files),
        "created_at": created_at,
    }
    path = manifest_path(root, region, year, month)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def read_manifest(root: Path | str, region: str, year: int, month: int) -> dict | None:
    path = manifest_path(root, region, year, month)
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None
