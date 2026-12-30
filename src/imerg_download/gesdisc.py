"""Deterministic construction of GES DISC OTF subsetter download URLs.

The verified web-export template shows every half-hour granule is reachable by
the same parametric URL; only the date, the half-hour slot and the BBOX change.
So instead of fragile string substitution on one template line, we *generate*
the URLs ourselves and use the template only to lock the constant parameters
(:func:`parse_template`).

Granule filename pattern (server side)::

    /data/GPM_L3/GPM_3IMERGHH.07/{YYYY}/{DDD}/
        3B-HHR.MS.MRG.3IMERG.{YYYYMMDD}-S{hhmmss}-E{hhmmss}.{minute_of_day}.V07B.HDF5

  - DDD            day-of-year, zero-padded to 3
  - minute_of_day  start-minute of the granule, zero-padded to 4 (0000..1410)
  - S.../E...      granule start (e.g. 003000) and end (start + 29:59)
"""

from __future__ import annotations

import calendar
import datetime as _dt
from dataclasses import dataclass
from typing import Iterator
from urllib.parse import urlencode, urlparse, parse_qs, unquote

from .config import PRODUCT, ProductConfig, Region, REGIONS, SLOTS_PER_DAY, bbox_to_gesdisc_compact


@dataclass(frozen=True)
class MonthFile:
    """One half-hour granule to download within a region/year/month."""

    region: str
    year: int
    month: int
    day: int
    slot: int            # 0..47
    filename: str        # source HDF5 basename
    label: str           # subset output basename (.SUB.nc4)
    url: str


def _slot_times(slot: int) -> tuple[str, str, str]:
    """Return (start_hhmmss, end_hhmmss, minute_of_day) for a half-hour slot."""

    start_min = slot * 30
    start_sec = start_min * 60
    end_sec = start_sec + 29 * 60 + 59  # 29:59 after start
    sh, sm, ss = start_sec // 3600, (start_sec % 3600) // 60, start_sec % 60
    eh, em, es = end_sec // 3600, (end_sec % 3600) // 60, end_sec % 60
    return f"{sh:02d}{sm:02d}{ss:02d}", f"{eh:02d}{em:02d}{es:02d}", f"{start_min:04d}"


def granule_basename(year: int, month: int, day: int, slot: int,
                     product: ProductConfig = PRODUCT) -> str:
    """Source HDF5 basename for one granule (no directory, no .SUB.nc4)."""

    start, end, mod = _slot_times(slot)
    ymd = f"{year:04d}{month:02d}{day:02d}"
    return (
        f"3B-HHR.MS.MRG.3IMERG.{ymd}-S{start}-E{end}.{mod}"
        f".V07{product.version_letter}.HDF5"
    )


def build_url(region: Region, year: int, month: int, day: int, slot: int,
              product: ProductConfig = PRODUCT) -> tuple[str, str, str]:
    """Build (filename, label, url) for a single granule.

    ``urlencode`` handles the percent-encoding so that, for example, the
    FILENAME path slashes become %2F and the BBOX commas become %2C -- matching
    the verified template byte-for-byte.
    """

    fname = granule_basename(year, month, day, slot, product)
    doy = _dt.date(year, month, day).timetuple().tm_yday
    server_path = f"{product.data_prefix}/{year:04d}/{doy:03d}/{fname}"
    label = f"{fname}.SUB.nc4"

    params = {
        "FILENAME": server_path,
        "DATASET_VERSION": product.dataset_version,
        "SERVICE": product.service,
        "SHORTNAME": product.short_name,
        "LABEL": label,
        "VERSION": product.api_version,
        "BBOX": bbox_to_gesdisc_compact(region),
        "VARIABLES": product.variables,
        "FORMAT": product.out_format,
    }
    url = f"{product.base_url}?{urlencode(params)}"
    return fname, label, url


def iter_month_files(region: Region | str, year: int, month: int,
                     product: ProductConfig = PRODUCT) -> Iterator[MonthFile]:
    """Yield every half-hour granule for one region/year/month (48 * days)."""

    if isinstance(region, str):
        region = REGIONS[region]
    ndays = calendar.monthrange(year, month)[1]
    for day in range(1, ndays + 1):
        for slot in range(SLOTS_PER_DAY):
            fname, label, url = build_url(region, year, month, day, slot, product)
            yield MonthFile(
                region=region.name, year=year, month=month, day=day,
                slot=slot, filename=fname, label=label, url=url,
            )


def expected_count(year: int, month: int) -> int:
    """Number of granules expected in a month (days * 48)."""

    return calendar.monthrange(year, month)[1] * SLOTS_PER_DAY


def parse_template(path: str) -> dict:
    """Read a GES DISC web-export links file and extract the constant params.

    Returns a dict with the stable parameters (SHORTNAME, DATASET_VERSION,
    SERVICE, VERSION, VARIABLES, FORMAT) plus the set of version letters and
    BBOX values seen.  Used to *verify* our hard-coded constants still match a
    fresh export, and to surface any drift (e.g. a new V07 letter).

    Lines that are not OTF ``HTTP_services.cgi`` URLs (documentation PDFs) are
    ignored.
    """

    keys = ("SHORTNAME", "DATASET_VERSION", "SERVICE", "VERSION", "VARIABLES", "FORMAT")
    seen: dict[str, set[str]] = {k: set() for k in keys}
    version_letters: set[str] = set()
    bboxes: set[str] = set()
    n_data = 0

    import base64
    import re

    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if "HTTP_services.cgi" not in line:
                continue
            n_data += 1
            qs = parse_qs(urlparse(line).query)
            for k in keys:
                if k in qs:
                    val = qs[k][0]
                    # GES DISC sometimes base64-encodes FORMAT (e.g. bmM0Lw -> nc4/)
                    if k == "FORMAT" and "/" not in unquote(val):
                        try:
                            val = base64.b64decode(val + "==").decode()
                        except Exception:
                            pass
                    seen[k].add(unquote(val))
            if "FILENAME" in qs:
                m = re.search(r"\.V07([A-Z])\.HDF5", unquote(qs["FILENAME"][0]))
                if m:
                    version_letters.add(m.group(1))
            if "BBOX" in qs:
                bboxes.add(unquote(qs["BBOX"][0]))

    return {
        "n_data_lines": n_data,
        "params": {k: sorted(v) for k, v in seen.items()},
        "version_letters": sorted(version_letters),
        "bboxes": sorted(bboxes),
    }
