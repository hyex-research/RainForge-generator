#!/usr/bin/env python
"""Crop the pre-processed GLOBAL hourly IMERG archive into per-region datacubes.

Use this instead of downloading when a global hourly archive already covers the
study period (e.g. a pre-processed archive under
.../GPM_3IMERGHH.07/Hourly/<YYYYDDD>.<HH>.nc).

Output matches data/raw/baysh_datacube_hourly.nc: precipitation[time, lat, lon],
float32, units mm (hourly accumulation). Missing source hours -> NaN (a regular
hourly time axis is kept); the count is recorded in the cube's attrs and logged.

Usage:
    python scripts/crop_global_imerg.py \
        --global-root /path/to/GPM_3IMERGHH.07/Hourly \
        --regions amazon saudi europe --start-year 2001 --end-year 2024 \
        --out data/processed
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

import numpy as np

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from imerg_download import REGIONS  # noqa: E402
from imerg_download.crop import crop_regions, write_cube  # noqa: E402

# Directory of the global hourly files <YYYYDDD>.<HH>.nc: --global-root or
# the environment variable IMERG_GLOBAL_HOURLY_ROOT.
DEFAULT_GLOBAL = os.environ.get("IMERG_GLOBAL_HOURLY_ROOT")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--global-root", default=DEFAULT_GLOBAL, required=DEFAULT_GLOBAL is None,
                   help="directory of the global hourly IMERG files "
                        "(default: $IMERG_GLOBAL_HOURLY_ROOT)")
    p.add_argument("--regions", nargs="+", default=list(REGIONS), choices=list(REGIONS))
    p.add_argument("--start-year", type=int, default=2001)
    p.add_argument("--end-year", type=int, default=2024)
    p.add_argument("--out", default="data/processed")
    p.add_argument("--workers", type=int, default=12,
                   help="Parallel reader processes (default: 12). The source is a "
                        "latency-bound network mount, so high parallelism helps.")
    p.add_argument("--complevel", type=int, default=4)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--log-level", default="INFO",
                   choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    args = p.parse_args(argv)

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s", datefmt="%H:%M:%S")
    log = logging.getLogger("crop_global_imerg")

    root = Path(args.global_root)
    if not root.is_dir():
        log.error("Global root not found: %s", root)
        return 1
    outdir = Path(args.out)

    todo = list(args.regions)
    if not args.overwrite:
        kept = []
        for r in todo:
            out_path = outdir / f"{r}_hourly.nc"
            if out_path.exists():
                log.info("Skipping %s: %s exists (use --overwrite).", r, out_path)
            else:
                kept.append(r)
        todo = kept
    if not todo:
        log.info("Nothing to do.")
        return 0

    cubes = crop_regions(root, todo, args.start_year, args.end_year,
                         workers=args.workers)
    for r, da in cubes.items():
        out_path = outdir / f"{r}_hourly.nc"
        write_cube(da, out_path, r, complevel=args.complevel)
        n_missing = int(np.isnan(da.values).any(axis=(1, 2)).sum())
        size_mb = out_path.stat().st_size / 1e6
        log.info("OK %s -> %s (%.1f MB, %d/%d hours missing)",
                 r, out_path, size_mb, n_missing, da.sizes["time"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
