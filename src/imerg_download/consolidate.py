"""Consolidate the raw IMERG granule tree into one analysis-ready datacube
per region (the slow part is opening ~1488 tiny files/month, so we read them
directly with netCDF4 -- ~9x faster than ``xr.open_mfdataset`` -- and write a
single compressed file that downstream code can load in ~0.04 s).

Output layout matches ``data/raw/baysh_datacube_hourly.nc``:
``precipitation[time, lat, lon]`` as float32.

Half-hourly granules are rates in mm/hr.  With ``--freq hourly`` they are
converted to accumulation (rate * 0.5 h) and summed into hourly totals (mm);
with ``--freq native`` they are kept as mm/hr.

No int16 packing -- data stays float32.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path

import numpy as np
import xarray as xr
from netCDF4 import Dataset

log = logging.getLogger(__name__)

# 3B-HHR.MS.MRG.3IMERG.20010101-S000000-E002959.0000.V07B.HDF5.SUB.nc4
_TS_RE = re.compile(r"3IMERG\.(\d{8})-S(\d{6})-E\d{6}\.")


def _granule_time(path: Path) -> np.datetime64:
    """Nominal timestamp (granule start) parsed from the filename."""

    m = _TS_RE.search(path.name)
    if not m:
        raise ValueError(f"Cannot parse timestamp from {path.name}")
    ymd, hms = m.group(1), m.group(2)
    iso = f"{ymd[:4]}-{ymd[4:6]}-{ymd[6:8]}T{hms[:2]}:{hms[2:4]}:{hms[4:6]}"
    return np.datetime64(iso)


def _list_granules(region_dir: Path) -> list[Path]:
    """All .nc4 granules under a region, in chronological order."""

    files = [p for p in region_dir.rglob("*.nc4")]
    # Filename sort == chronological (zero-padded date + 4-digit minute-of-day).
    return sorted(files, key=lambda p: p.name)


def _read_grid(sample: Path) -> tuple[np.ndarray, np.ndarray, bool]:
    """Return (lat, lon, needs_transpose).

    IMERG stores precipitation as (time, lon, lat).  ``needs_transpose`` is
    True when the in-file order is lon-before-lat, so a per-granule read can be
    transposed to the canonical (lat, lon) used by the output cube (matching
    data/raw/baysh_datacube_hourly.nc).
    """

    with Dataset(sample) as nc:
        lat = np.asarray(nc.variables["lat"][:], dtype="float32")
        lon = np.asarray(nc.variables["lon"][:], dtype="float32")
        nontime = [d for d in nc.variables["precipitation"].dimensions if d != "time"]
        needs_transpose = nontime == ["lon", "lat"]
    return lat, lon, needs_transpose


def _read_one(path: Path, transpose: bool) -> np.ndarray:
    with Dataset(path) as nc:
        data = np.asarray(nc.variables["precipitation"][0], dtype="float32")
    return data.T if transpose else data  # (lon, lat) -> (lat, lon)


def load_region(region_dir: Path) -> xr.DataArray:
    """Read every granule under ``region_dir`` into a (time, lat, lon) array.

    Direct netCDF4 reads into a preallocated array -- ~9x faster than
    ``open_mfdataset`` for many small files.  Reads are serial because the
    HDF5 library is not thread-safe (concurrent opens segfault); serial is
    still fast (~1 s per 1488-granule month).
    """

    files = _list_granules(region_dir)
    if not files:
        raise FileNotFoundError(f"No .nc4 granules under {region_dir}")
    lat, lon, transpose = _read_grid(files[0])
    n = len(files)
    log.info("Reading %d granules from %s (%d lat x %d lon, transpose=%s)...",
             n, region_dir, lat.size, lon.size, transpose)

    arr = np.empty((n, lat.size, lon.size), dtype="float32")
    times = np.empty(n, dtype="datetime64[s]")
    for i, p in enumerate(files):
        times[i] = _granule_time(p)
        arr[i] = _read_one(p, transpose)

    da = xr.DataArray(
        arr, dims=("time", "lat", "lon"),
        coords={"time": times, "lat": lat, "lon": lon},
        name="precipitation",
    )
    # Guard against any out-of-order / duplicate granules.
    da = da.sortby("time")
    _, idx = np.unique(da["time"].values, return_index=True)
    if idx.size != da.sizes["time"]:
        log.warning("%s: dropped %d duplicate timestamps",
                    region_dir.name, da.sizes["time"] - idx.size)
        da = da.isel(time=np.sort(idx))
    return da


def to_hourly(da: xr.DataArray) -> xr.DataArray:
    """Half-hourly rate (mm/hr) -> hourly accumulation (mm).

    accumulation per granule = rate * 0.5 h, then sum within each clock hour.
    """

    accum = da * 0.5
    hourly = accum.resample(time="1h").sum()
    hourly.name = "precipitation"
    hourly.attrs["units"] = "mm"
    hourly.attrs["long_name"] = "hourly precipitation accumulation"
    return hourly.astype("float32")


def consolidate_region(
    region_dir: Path,
    out_path: Path,
    *,
    freq: str = "hourly",
    fmt: str = "netcdf",
    complevel: int = 4,
    time_chunk: int = 512,
) -> Path:
    """Read a region's granules and write a single compressed cube.

    ``freq``: 'hourly' (mm accumulation) or 'native' (mm/hr half-hourly).
    ``fmt`` : 'netcdf' or 'zarr'.
    """

    da = load_region(region_dir)
    if freq == "hourly":
        da = to_hourly(da)
    elif freq == "native":
        da.attrs["units"] = "mm/hr"
        da.attrs["long_name"] = "half-hourly precipitation rate"
    else:
        raise ValueError(f"freq must be 'hourly' or 'native', got {freq!r}")

    da = da.astype("float32")
    ds = da.to_dataset(name="precipitation")
    ds.attrs["source"] = "GPM IMERG Final HH V07 (GPM_3IMERGHH_07), Grid/precipitation"
    ds.attrs["region"] = region_dir.name
    ds.attrs["temporal_resolution"] = freq

    out_path.parent.mkdir(parents=True, exist_ok=True)
    log.info("Writing %s cube -> %s (%d timesteps, float32, %s)",
             freq, out_path, ds.sizes["time"], fmt)

    if fmt == "netcdf":
        enc = {"precipitation": {"zlib": True, "complevel": complevel}}
        ds.to_netcdf(out_path, encoding=enc)
    elif fmt == "zarr":
        import numcodecs
        ds = ds.chunk({"time": time_chunk})
        enc = {"precipitation": {"compressor": numcodecs.Blosc("zstd", clevel=complevel)}}
        ds.to_zarr(out_path, mode="w", consolidated=True, encoding=enc)
    else:
        raise ValueError(f"fmt must be 'netcdf' or 'zarr', got {fmt!r}")

    ds.close()
    return out_path
