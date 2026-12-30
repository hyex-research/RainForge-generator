#!/usr/bin/env python
"""Backfill NaN (missing) hours in the per-region hourly cubes via OPeNDAP.

The global archive crop leaves some 2024 hours missing (the archive's processing
skipped them, but the underlying IMERG granules exist on GES DISC). For each
missing hour we download its two half-hour granules (subset to the region) via
OPeNDAP, aggregate to an hourly accumulation (rate*0.5h, summed -> mm), and fill
the cube in place. Hours that still fail (e.g. a true server 404) stay NaN.

Usage:
    python scripts/backfill_imerg_hours.py --processed-dir data/processed \
        --regions amazon saudi europe --max-workers 6
"""

from __future__ import annotations

import argparse
import logging
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from netCDF4 import Dataset

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from imerg_download import make_session, REGIONS  # noqa: E402
from imerg_download.auth import EarthdataAuthError, save_cookies  # noqa: E402
from imerg_download.downloader import download_file, DownloadError  # noqa: E402
from imerg_download import opendap  # noqa: E402

log = logging.getLogger("backfill_imerg")


def missing_hours(da: xr.DataArray) -> list[pd.Timestamp]:
    mask = np.isnan(da.values).any(axis=(1, 2))
    return [pd.Timestamp(t) for t in da["time"].values[mask]]


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--processed-dir", default="data/processed")
    p.add_argument("--regions", nargs="+", default=list(REGIONS), choices=list(REGIONS))
    p.add_argument("--max-workers", type=int, default=6)
    p.add_argument("--tmp", default="/tmp/imerg_backfill")
    p.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING"])
    args = p.parse_args(argv)
    logging.basicConfig(level=getattr(logging, args.log_level),
                        format="%(asctime)s %(levelname)-7s %(message)s", datefmt="%H:%M:%S")

    pdir = Path(args.processed_dir)
    tmp = Path(args.tmp); tmp.mkdir(parents=True, exist_ok=True)

    try:
        session = make_session()
    except EarthdataAuthError as exc:
        log.error("Auth failed:\n%s", exc)
        return 1

    rc = 0
    for region in args.regions:
        cube_path = pdir / f"{region}_hourly.nc"
        if not cube_path.exists():
            log.warning("Skipping %s: %s not found", region, cube_path)
            continue
        ds = xr.open_dataset(cube_path).load()
        da = ds["precipitation"]
        miss = missing_hours(da)
        if not miss:
            log.info("%s: no missing hours, nothing to do.", region)
            ds.close()
            continue
        log.info("%s: %d missing hours to backfill.", region, len(miss))

        # Build the download jobs: 2 half-hour slots per missing hour.
        reg = REGIONS[region]
        idx = opendap.region_indices(reg)
        jobs = []  # (hour_ts, slot, dest, url)
        for ts in miss:
            for half in (0, 1):
                slot = ts.hour * 2 + half
                _, label, url = opendap.build_url(reg, ts.year, ts.month, ts.day,
                                                  slot, indices=idx)
                dest = tmp / f"{region}_{ts.strftime('%Y%m%d_%H')}_{half}.nc4"
                jobs.append((ts, slot, dest, url))

        # Download in parallel (threads ok: requests Session is thread-safe).
        def _dl(job):
            ts, slot, dest, url = job
            try:
                download_file(session, url, dest, retries=5, timeout=120)
                return (ts, dest, None)
            except (DownloadError, EarthdataAuthError) as exc:
                return (ts, dest, exc)

        results = {}
        with ThreadPoolExecutor(max_workers=args.max_workers) as pool:
            for ts, dest, err in pool.map(_dl, jobs):
                results.setdefault(ts, []).append((dest, err))
        save_cookies(session)

        # Aggregate each hour (read serially; HDF5 not thread-safe) and fill.
        tindex = {pd.Timestamp(t): i for i, t in enumerate(da["time"].values)}
        filled = failed = 0
        for ts, parts in results.items():
            if any(err is not None for _, err in parts) or len(parts) != 2:
                failed += 1
                continue
            try:
                halves = []
                for dest, _ in parts:
                    with Dataset(dest) as nc:
                        arr = np.asarray(nc.variables["precipitation"][0], "float32")  # (lon,lat)
                    halves.append(arr.T)  # -> (lat, lon), lat ascending (raw south-up)
                hourly = 0.5 * (halves[0] + halves[1])  # mm
                da.values[tindex[ts]] = hourly
                filled += 1
            except (OSError, KeyError) as exc:
                log.warning("%s %s: aggregate failed (%s)", region, ts, exc)
                failed += 1

        # Persist updated cube.
        ds["precipitation"] = da
        n_remaining = int(np.isnan(da.values).any(axis=(1, 2)).sum())
        ds.attrs["n_missing_hours"] = n_remaining
        tmp_out = cube_path.with_suffix(".nc.tmp")
        ds.to_netcdf(tmp_out, encoding={"precipitation": {"zlib": True, "complevel": 4}})
        ds.close()
        tmp_out.replace(cube_path)
        log.info("%s: filled %d, failed %d, remaining NaN-hours %d -> %s",
                 region, filled, failed, n_remaining, cube_path)
        if n_remaining:
            rc = max(rc, 2)

    shutil.rmtree(tmp, ignore_errors=True)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
