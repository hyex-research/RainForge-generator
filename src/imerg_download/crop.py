"""Crop a pre-processed GLOBAL hourly IMERG files into per-region
datacubes -- no download needed when the global archive already covers the
study period.

Source layout (read-only):
    <root>/<YYYYDDD>.<HH>.nc   e.g. 2001001.00.nc
    each = one global hourly field: precipitation[time=1, lat=1800, lon=3600],
    units 'mm h-1' (hourly-mean rate == hourly accumulation in mm), float32.

IMPORTANT: these processed files store latitude NORTH-to-SOUTH (descending),
unlike the raw IMERG HDF5 (south-up).  We therefore select each region by its
actual lat/lon coordinate VALUES (read from a sample file), never by assumed
index math, and flip the output to ascending latitude to match
data/raw/baysh_datacube_hourly.nc.
"""

from __future__ import annotations

import datetime as _dt
import logging
import re
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from netCDF4 import Dataset

from .config import REGIONS, Region

log = logging.getLogger(__name__)

_FN_RE = re.compile(r"(\d{4})(\d{3})\.(\d{2})\.nc$")
_EPS = 1e-6


def parse_time(path: Path) -> np.datetime64 | None:
    """Parse YYYYDDD.HH.nc -> np.datetime64, or None if the name doesn't match."""

    m = _FN_RE.search(path.name)
    if not m:
        return None
    year, doy, hour = int(m.group(1)), int(m.group(2)), int(m.group(3))
    d = _dt.date(year, 1, 1) + _dt.timedelta(days=doy - 1)
    return np.datetime64(f"{d.isoformat()}T{hour:02d}:00:00")


def list_files(root: Path, start_year: int, end_year: int) -> list[Path]:
    """All global hourly files whose year is in [start_year, end_year], sorted."""

    files = []
    for p in root.glob("*.nc"):
        m = _FN_RE.search(p.name)
        if m and start_year <= int(m.group(1)) <= end_year:
            files.append(p)
    return sorted(files, key=lambda p: p.name)


def region_slices(sample: Path, regions: list[str]) -> dict[str, dict]:
    """For each region, the (lat, lon) index slices into the GLOBAL grid plus the
    cropped coordinate arrays -- computed from the sample file's real coords.
    """

    with Dataset(sample) as nc:
        glat = np.asarray(nc.variables["lat"][:], dtype="float64")
        glon = np.asarray(nc.variables["lon"][:], dtype="float64")

    out: dict[str, dict] = {}
    for name in regions:
        r: Region = REGIONS[name]
        jidx = np.where((glat >= r.south - _EPS) & (glat <= r.north + _EPS))[0]
        iidx = np.where((glon >= r.west - _EPS) & (glon <= r.east + _EPS))[0]
        if jidx.size == 0 or iidx.size == 0:
            raise ValueError(f"Region {name} maps to an empty slice of the global grid.")
        lat_sl = slice(int(jidx.min()), int(jidx.max()) + 1)
        lon_sl = slice(int(iidx.min()), int(iidx.max()) + 1)
        lat_vals = glat[lat_sl].astype("float32")
        lon_vals = glon[lon_sl].astype("float32")
        flip_lat = bool(lat_vals[0] > lat_vals[-1])   # descending -> flip to ascending
        out[name] = {
            "lat_sl": lat_sl, "lon_sl": lon_sl,
            "lat": lat_vals[::-1] if flip_lat else lat_vals,
            "lon": lon_vals, "flip_lat": flip_lat,
        }
        log.info("region %s: %d lat x %d lon, lat %.2f..%.2f lon %.2f..%.2f (flip_lat=%s)",
                 name, lat_vals.size, lon_vals.size,
                 float(out[name]["lat"][0]), float(out[name]["lat"][-1]),
                 float(lon_vals[0]), float(lon_vals[-1]), flip_lat)
    return out


# Module-level spec used by worker processes (set per chunk via the argument).
def _read_chunk(args):
    """Worker: read a list of files, return (times, {region: stacked (n,lat,lon)}).

    Runs in a separate process so each opens its own HDF5 handles (the library
    is not thread-safe, but process isolation is fine).  The network mount is
    latency-bound, so many parallel workers overlap their round-trips.
    """

    files, spec = args   # spec: {region: (lat_sl, lon_sl, flip_lat)}
    times: list = []
    out = {r: [] for r in spec}
    for f in files:
        t = parse_time(f)
        if t is None:
            continue
        with Dataset(f) as nc:
            var = nc.variables["precipitation"]
            for r, (lat_sl, lon_sl, flip) in spec.items():
                sub = np.asarray(var[0, lat_sl, lon_sl], dtype="float32")
                out[r].append(sub[::-1, :] if flip else sub)
        times.append(t)
    stacked = {r: (np.stack(v) if v else np.empty((0,), "float32")) for r, v in out.items()}
    return times, stacked


def crop_regions(
    root: Path,
    regions: list[str],
    start_year: int,
    end_year: int,
    *,
    workers: int = 12,
    chunk_size: int = 500,
) -> dict[str, xr.DataArray]:
    """Pass over the global files (parallel across processes); return one
    (time, lat, lon) cube per region on a complete hourly axis (missing -> NaN).
    """

    files = list_files(root, start_year, end_year)
    if not files:
        raise FileNotFoundError(f"No YYYYDDD.HH.nc files for {start_year}-{end_year} in {root}")
    slc = region_slices(files[0], regions)
    spec = {r: (slc[r]["lat_sl"], slc[r]["lon_sl"], slc[r]["flip_lat"]) for r in regions}

    times = pd.date_range(f"{start_year}-01-01", f"{end_year}-12-31 23:00", freq="1h")
    tpos = {t.to_datetime64(): i for i, t in enumerate(times)}
    arrs = {r: np.full((len(times), slc[r]["lat"].size, slc[r]["lon"].size),
                       np.nan, dtype="float32") for r in regions}

    chunks = [files[i:i + chunk_size] for i in range(0, len(files), chunk_size)]
    log.info("Cropping %d global files in %d chunks x %d workers -> %d-hour axis (%s..%s)...",
             len(files), len(chunks), workers, len(times), times[0], times[-1])

    n_used = 0
    done_chunks = 0
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(_read_chunk, (c, spec)) for c in chunks]
        for fut in as_completed(futs):
            ctimes, stacked = fut.result()
            idx = np.array([tpos.get(np.datetime64(t)) for t in ctimes])
            for r in regions:
                data = stacked[r]
                for k, i in enumerate(idx):
                    if i is not None:
                        arrs[r][i] = data[k]
            n_used += sum(1 for i in idx if i is not None)
            done_chunks += 1
            if done_chunks % 50 == 0:
                log.info("  ...%d/%d chunks (%d files placed)",
                         done_chunks, len(chunks), n_used)

    n_missing = len(times) - n_used
    log.info("Placed %d files; %d of %d hours missing (-> NaN).",
             n_used, n_missing, len(times))

    cubes = {}
    for r in regions:
        da = xr.DataArray(
            arrs[r], dims=("time", "lat", "lon"),
            coords={"time": times.values, "lat": slc[r]["lat"], "lon": slc[r]["lon"]},
            name="precipitation",
        )
        da.attrs["units"] = "mm"            # hourly accumulation (mm h-1 * 1 h)
        da.attrs["long_name"] = "hourly precipitation accumulation"
        cubes[r] = da
    return cubes


def write_cube(da: xr.DataArray, out_path: Path, region: str,
               complevel: int = 4) -> Path:
    ds = da.to_dataset(name="precipitation")
    ds.attrs["source"] = "GPM IMERG Final HH V07 hourly (cropped from global archive)"
    ds.attrs["region"] = region
    ds.attrs["temporal_resolution"] = "hourly"
    n_missing = int(np.isnan(da.values).any(axis=(1, 2)).sum())
    ds.attrs["n_missing_hours"] = n_missing
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ds.to_netcdf(out_path, encoding={"precipitation": {"zlib": True, "complevel": complevel}})
    ds.close()
    return out_path
