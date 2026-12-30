#!/usr/bin/env python
"""X6: what the raw IMERG Final V07 half-hours say about the six suspicious
Saudi cell-hours (5 x 100.000 mm/h on 2020-10-03/04, 1 x 63.5 mm/h on 10-06).

Reads the full granules fetched by x6_fetch.py (cloud source) and writes to
audit/revision/x6/:
  x6_cropped.nc            all 10 variables, box 44-49 E, 22.5-27.5 N, every half hour
  x6_cellhours.csv         each suspicious cell-hour: both half-hours, every variable,
                           and the hourly value rebuilt as in consolidate.to_hourly
  x6_neighbourhood.csv     5 x 5 cells around each cell, both half-hours
  x6_cell_series.csv       half-hourly series of the four cells over 10-03..10-06
  x6_granule_stats.csv     per granule: global and box maxima, and how often the
                           exact values 100 and 200 mm/h occur globally
Nothing is deleted. No credentials are read here.
"""
from __future__ import annotations

from pathlib import Path

import netCDF4
import numpy as np
import pandas as pd
import xarray as xr

ROOT = Path(__file__).resolve().parents[3]
RAW = ROOT / "audit/revision/x6/raw"
OUT = ROOT / "audit/revision/x6"
TOP = ["precipitation", "randomError", "probabilityLiquidPrecipitation", "precipitationQualityIndex"]
MID = ["MWprecipitation", "MWprecipSource", "MWobservationTime", "IRprecipitation", "IRinfluence",
       "precipitationUncal"]
SUSPECT = [("2020-10-03T09", 24.65, 46.75), ("2020-10-03T09", 24.75, 46.75), ("2020-10-03T10", 24.65, 46.75),
           ("2020-10-04T10", 24.65, 46.85), ("2020-10-04T11", 24.65, 46.85), ("2020-10-06T23", 24.45, 46.95)]
LON = -179.95 + 0.1 * np.arange(3600)
LAT = -89.95 + 0.1 * np.arange(1800)
BOX = (np.flatnonzero((LON >= 44 - 1e-6) & (LON <= 49 + 1e-6)), np.flatnonzero((LAT >= 22.5 - 1e-6) & (LAT <= 27.5 + 1e-6)))


def slot_time(path: Path) -> np.datetime64:
    s = path.name.split(".")[4]                       # 20201003-S090000-E092959
    return np.datetime64(f"{s[:4]}-{s[4:6]}-{s[6:8]}T{s[10:12]}:{s[12:14]}")


def read(path: Path):
    n = netCDF4.Dataset(path)
    n.set_auto_mask(False)
    g, i = n.groups["Grid"], n.groups["Grid"].groups["Intermediate"]
    out = {v: np.asarray(g.variables[v][0]) for v in TOP}
    out.update({v: np.asarray(i.variables[v][0]) for v in MID})
    n.close()
    return out                                          # each (lon=3600, lat=1800)


files = sorted(RAW.glob("3B-HHR*.HDF5"), key=slot_time)
times = np.array([slot_time(p) for p in files])
li, ji = BOX
crop = {v: [] for v in TOP + MID}
gstats = []
for p in files:
    d = read(p)
    for v in crop:
        crop[v].append(d[v][np.ix_(li, ji)].T)          # -> (lat, lon)
    pr = d["precipitation"]
    valid = pr > -9990
    box = pr[np.ix_(li, ji)]
    gstats.append(dict(time=slot_time(p), global_max=float(pr[valid].max()),
                       global_n_eq_100=int((pr == 100.0).sum()), global_n_eq_200=int((pr == 200.0).sum()),
                       global_n_ge_100=int((pr >= 100.0).sum()), box_max=float(box.max()),
                       uncal_global_max=float(d["precipitationUncal"][d["precipitationUncal"] > -9990].max()),
                       mw_global_max=float(d["MWprecipitation"][d["MWprecipitation"] > -9990].max())))

ds = xr.Dataset({v: (("time", "lat", "lon"), np.stack(a)) for v, a in crop.items()},
                coords={"time": times, "lat": LAT[ji].round(2), "lon": LON[li].round(2)})
ds.attrs.update(source="GPM IMERG Final V07B half-hourly (GPM_3IMERGHH.07), cropped by audit/revision/scripts/x6_analyze.py",
                fill_value="-9999.9 (float) / -9999 (int), not masked")
ds.to_netcdf(OUT / "x6_cropped.nc")
pd.DataFrame(gstats).to_csv(OUT / "x6_granule_stats.csv", index=False)

proc = xr.open_dataset(ROOT / "data/processed/saudi_hourly.nc")["precipitation"]
rows, nb, ser = [], [], []
for hour, lat, lon in SUSPECT:
    h0 = np.datetime64(hour)
    for k, t in enumerate((h0, h0 + np.timedelta64(30, "m"))):
        rec = dict(cell_hour=hour, lat=lat, lon=lon, half_hour=str(t))
        for v in TOP + MID:
            rec[v] = float(ds[v].sel(time=t, lat=lat, lon=lon, method="nearest"))
        rows.append(rec)
        win = ds["precipitation"].sel(time=t).sel(lat=slice(lat - 0.25, lat + 0.25), lon=slice(lon - 0.25, lon + 0.25))
        for la in win.lat.values:
            for lo in win.lon.values:
                nb.append(dict(cell_hour=hour, center_lat=lat, center_lon=lon, half_hour=str(t), lat=float(la), lon=float(lo),
                               precipitation=float(win.sel(lat=la, lon=lo)),
                               MWprecipitation=float(ds["MWprecipitation"].sel(time=t, lat=la, lon=lo)),
                               IRprecipitation=float(ds["IRprecipitation"].sel(time=t, lat=la, lon=lo)),
                               precipitationUncal=float(ds["precipitationUncal"].sel(time=t, lat=la, lon=lo))))
    a, b = rows[-2]["precipitation"], rows[-1]["precipitation"]
    for r in rows[-2:]:
        r["hourly_rebuilt_mm"] = 0.5 * (max(a, 0) + max(b, 0))
        r["hourly_processed_mm"] = float(proc.sel(time=h0, lat=lat, lon=lon, method="nearest"))
for lat, lon in sorted({(la, lo) for _, la, lo in SUSPECT}):
    s = ds.sel(lat=lat, lon=lon, method="nearest")
    for t in ds.time.values:
        ser.append(dict(lat=lat, lon=lon, time=str(t), **{v: float(s[v].sel(time=t)) for v in
                                                            ("precipitation", "MWprecipitation", "IRprecipitation",
                                                             "precipitationUncal", "precipitationQualityIndex")}))
pd.DataFrame(rows).to_csv(OUT / "x6_cellhours.csv", index=False)
pd.DataFrame(nb).to_csv(OUT / "x6_neighbourhood.csv", index=False)
pd.DataFrame(ser).to_csv(OUT / "x6_cell_series.csv", index=False)
pd.set_option("display.width", 250)
print(pd.DataFrame(rows).round(3).to_string(index=False))
