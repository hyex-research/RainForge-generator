"""OPeNDAP (Hyrax) download path -- an alternative to the OTF subsetter.

GES DISC exposes every IMERG granule over OPeNDAP at
``.../opendap/GPM_L3/GPM_3IMERGHH.07/<YYYY>/<DDD>/<granule>.HDF5``.  Hyrax can
return a NetCDF-4 file containing only a constrained slice via the DAP4
constraint expression endpoint ``<granule>.dap.nc4?dap4.ce=...``.

We request exactly the same 30x30 region the OTF subsetter returns, so the
files are interchangeable: same ``.SUB.nc4`` basename, same data tree, so
download skip-logic, the checker, and the consolidator all work unchanged.

Why it may be faster: Hyrax serves a fixed array slice (index-based) rather
than running the on-the-fly subsetter that regenerates a file per request.

Grid (verified from the DDS): precipitation[time=1][lon=3600][lat=1800],
0.1 deg, cell centres at lon=-179.95+0.1*i, lat=-89.95+0.1*j.
"""

from __future__ import annotations

from typing import Iterator

import numpy as np

from .config import PRODUCT, ProductConfig, Region, REGIONS
from .gesdisc import MonthFile, granule_basename
import datetime as _dt

OPENDAP_BASE = "https://gpm1.gesdisc.eosdis.nasa.gov/opendap/GPM_L3/GPM_3IMERGHH.07"

# Global IMERG grid definition (0.1 deg).
_N_LON, _N_LAT = 3600, 1800
_LON0, _LAT0 = -179.95, -89.95
_DLON = _DLAT = 0.1
_EPS = 1e-6


def region_indices(region: Region) -> tuple[tuple[int, int], tuple[int, int]]:
    """Return ((lon_start, lon_stop), (lat_start, lat_stop)) INCLUSIVE indices.

    Selects exactly the cells whose centres fall inside the region box, which
    reproduces the OTF subsetter's 30x30 footprint.
    """

    lon_c = _LON0 + _DLON * np.arange(_N_LON)
    lat_c = _LAT0 + _DLAT * np.arange(_N_LAT)
    li = np.where((lon_c >= region.west - _EPS) & (lon_c <= region.east + _EPS))[0]
    ji = np.where((lat_c >= region.south - _EPS) & (lat_c <= region.north + _EPS))[0]
    if li.size == 0 or ji.size == 0:
        raise ValueError(f"Region {region.name} maps to an empty grid slice.")
    return (int(li[0]), int(li[-1])), (int(ji[0]), int(ji[-1]))


def build_url(region: Region, year: int, month: int, day: int, slot: int,
              product: ProductConfig = PRODUCT,
              indices: tuple[tuple[int, int], tuple[int, int]] | None = None,
              ) -> tuple[str, str, str]:
    """Build (filename, label, opendap_url) for one granule subset."""

    (l0, l1), (j0, j1) = indices if indices is not None else region_indices(region)
    fname = granule_basename(year, month, day, slot, product)
    doy = _dt.date(year, month, day).timetuple().tm_yday
    granule_url = f"{OPENDAP_BASE}/{year:04d}/{doy:03d}/{fname}"
    # DAP4 constraint expression: precipitation slice + its coord vars.
    ce = (f"dap4.ce=/precipitation[0][{l0}:{l1}][{j0}:{j1}]"
          f";/lat[{j0}:{j1}];/lon[{l0}:{l1}];/time[0]")
    url = f"{granule_url}.dap.nc4?{ce}"
    label = f"{fname}.SUB.nc4"   # same basename as the OTF path -> interchangeable
    return fname, label, url


def iter_month_files(region: Region | str, year: int, month: int,
                     product: ProductConfig = PRODUCT) -> Iterator[MonthFile]:
    """Yield every half-hour granule for a region/year/month as OPeNDAP subsets."""

    import calendar
    from .config import SLOTS_PER_DAY

    if isinstance(region, str):
        region = REGIONS[region]
    indices = region_indices(region)
    ndays = calendar.monthrange(year, month)[1]
    for day in range(1, ndays + 1):
        for slot in range(SLOTS_PER_DAY):
            fname, label, url = build_url(region, year, month, day, slot,
                                          product, indices)
            yield MonthFile(region=region.name, year=year, month=month, day=day,
                            slot=slot, filename=fname, label=label, url=url)
