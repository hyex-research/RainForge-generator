#!/usr/bin/env python
"""Consolidate the raw IMERG granule tree into one compressed datacube per region.

Turns data/imerg_raw/<region>/<year>/<month>/*.nc4 (thousands of tiny files,
slow to open) into a single analysis-ready file per region, matching the
layout of data/raw/baysh_datacube_hourly.nc:  precipitation[time, lat, lon],
float32.

Why: loading one consolidated file is ~250x faster than open_mfdataset over the
raw granules; the consolidation itself reads granules directly with netCDF4
(~9x faster than open_mfdataset).

Units:
  --freq hourly  (default) : rate(mm/hr) * 0.5h summed to hourly totals -> mm
  --freq native            : kept as half-hourly rate -> mm/hr

Data stays float32 (no int16 packing).

Usage:
    # one region (uses whatever months are present under the raw tree)
    python scripts/consolidate_imerg.py --regions amazon --freq hourly

    # all three regions, hourly NetCDF cubes into data/processed/
    python scripts/consolidate_imerg.py --regions amazon saudi europe \
        --freq hourly --out data/processed

    # keep native half-hourly resolution, as Zarr
    python scripts/consolidate_imerg.py --regions amazon --freq native --format zarr
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from imerg_download import REGIONS  # noqa: E402
from imerg_download.consolidate import consolidate_region  # noqa: E402


def main(argv=None) -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--regions", nargs="+", default=list(REGIONS), choices=list(REGIONS))
    p.add_argument("--root", default="data/imerg_raw", help="Raw granule tree.")
    p.add_argument("--out", default="data/processed", help="Output directory.")
    p.add_argument("--freq", choices=["hourly", "native"], default="hourly")
    p.add_argument("--format", dest="fmt", choices=["netcdf", "zarr"], default="netcdf")
    p.add_argument("--complevel", type=int, default=4)
    p.add_argument("--overwrite", action="store_true",
                   help="Re-consolidate even if the output already exists.")
    p.add_argument("--log-level", default="INFO",
                   choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    args = p.parse_args(argv)

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        datefmt="%H:%M:%S")
    log = logging.getLogger("consolidate_imerg")

    root = Path(args.root)
    outdir = Path(args.out)
    ext = ".nc" if args.fmt == "netcdf" else ".zarr"

    rc = 0
    for region in args.regions:
        region_dir = root / region
        if not region_dir.is_dir():
            log.warning("Skipping %s: no raw tree at %s", region, region_dir)
            rc = 2
            continue
        out_path = outdir / f"{region}_{args.freq}{ext}"
        if out_path.exists() and not args.overwrite:
            log.info("Skipping %s: %s exists (use --overwrite).", region, out_path)
            continue
        try:
            written = consolidate_region(
                region_dir, out_path,
                freq=args.freq, fmt=args.fmt, complevel=args.complevel,
            )
            size_mb = (sum(f.stat().st_size for f in written.rglob("*"))
                       if written.is_dir() else written.stat().st_size) / 1e6
            log.info("OK %s -> %s (%.1f MB)", region, written, size_mb)
        except (FileNotFoundError, ValueError) as exc:
            log.error("FAILED %s: %s", region, exc)
            rc = 1
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
