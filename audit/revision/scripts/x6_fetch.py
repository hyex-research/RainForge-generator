"""X6: fetch raw IMERG Final V07 half-hourly granules around the six suspicious
Saudi cell-hours (2020-10-03..06, Riyadh), with every quality variable.

Two sources:
  opendap  gpm1 OPeNDAP subsets (box + 1 degree margin, all variables); small files
  cloud    full global granules from data.gesdisc.earthdata.nasa.gov (~8.6 MB each),
           used when gpm1 is unreachable (it was on 2026-12-13); the analysis
           script crops them, and the full files can be deleted afterwards
           (their SHA-256 are kept in the manifest written here).

Credentials come only from ~/.netrc through imerg_download.auth.make_session;
nothing about them is written here, in the log or in the output files.

Usage: python audit/revision/scripts/x6_fetch.py OUTDIR [opendap|cloud]
"""
from __future__ import annotations

import datetime as dt
import hashlib
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))
from imerg_download.auth import make_session          # noqa: E402
from imerg_download.gesdisc import granule_basename    # noqa: E402

OPENDAP = "https://gpm1.gesdisc.eosdis.nasa.gov/opendap/GPM_L3/GPM_3IMERGHH.07"
CLOUD = "https://data.gesdisc.earthdata.nasa.gov/data/GPM_L3/GPM_3IMERGHH.07"
VARS = ["precipitation", "precipitationUncal", "MWprecipitation", "MWprecipSource",
        "MWobservationTime", "IRprecipitation", "IRinfluence",
        "precipitationQualityIndex", "probabilityLiquidPrecipitation", "randomError"]
# Saudi box 45-48 E, 23.5-26.5 N plus a 1 degree margin.
WEST, EAST, SOUTH, NORTH = 44.0, 49.0, 22.5, 27.5
DAYS = [dt.date(2020, 10, d) for d in range(3, 7)]


def indices():
    lon_c = -179.95 + 0.1 * np.arange(3600)
    lat_c = -89.95 + 0.1 * np.arange(1800)
    li = np.where((lon_c >= WEST - 1e-6) & (lon_c <= EAST + 1e-6))[0]
    ji = np.where((lat_c >= SOUTH - 1e-6) & (lat_c <= NORTH + 1e-6))[0]
    return (int(li[0]), int(li[-1])), (int(ji[0]), int(ji[-1]))


def main(outdir: Path, source: str = "cloud") -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    (l0, l1), (j0, j1) = indices()
    ce = ";".join([f"/{v}[0][{l0}:{l1}][{j0}:{j1}]" for v in VARS]
                  + [f"/lat[{j0}:{j1}]", f"/lon[{l0}:{l1}]", "/time[0]"])
    jobs = []
    for d in DAYS:
        doy = d.timetuple().tm_yday
        for slot in range(48):
            fn = granule_basename(d.year, d.month, d.day, slot)
            if source == "opendap":
                jobs.append((outdir / f"{fn}.x6.nc4",
                             f"{OPENDAP}/{d.year:04d}/{doy:03d}/{fn}.dap.nc4?dap4.ce={ce}"))
            else:
                jobs.append((outdir / fn, f"{CLOUD}/{d.year:04d}/{doy:03d}/{fn}"))
    session = make_session()

    def fetch(job):
        path, url = job
        if path.exists() and path.stat().st_size > 0:
            return path.name, "skip"
        err = ""
        for attempt in range(6):
            try:
                r = session.get(url, timeout=180)
                if r.status_code == 200 and r.content[:4] == b"\x89HDF":
                    tmp = path.with_suffix(".part")
                    tmp.write_bytes(r.content)
                    tmp.rename(path)
                    return path.name, "ok"
                err = f"HTTP {r.status_code}"
            except Exception as exc:  # noqa: BLE001 - retried, then reported
                err = type(exc).__name__
            time.sleep(min(10 * 2 ** attempt, 300))      # capped exponential backoff
        return path.name, f"FAILED ({err})"

    with ThreadPoolExecutor(max_workers=2) as ex:
        results = list(ex.map(fetch, jobs))
    bad = [(n, s) for n, s in results if s.startswith("FAILED")]
    print(f"granules: {len(results)}, failed: {len(bad)}")
    for n, s in bad:
        print(s, n)
    with open(outdir.parent / "raw_manifest.sha256", "w") as f:
        for p in sorted(q for q in outdir.iterdir() if q.is_file() and not q.name.endswith(".part")):
            f.write(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2] if len(sys.argv) > 2 else "cloud")
