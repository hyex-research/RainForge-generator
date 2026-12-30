#!/usr/bin/env python
"""Adjacent-event dependence with resampling uncertainty (replaces the independent-pair
standard errors of the round-3 summary, which are not used as evidence).

Runs: R0, R3, R4 (runs_fast/) and R7 (runs_r7/, when present). Two levels: tokens (sampler
output) and re-extracted events (same definition as the observed catalogue).

Statistics (pairs of consecutive items within one member; observed: the continuous record)
  rain_spearman        Spearman of areal rainfall of consecutive items
  duration_spearman    Spearman of durations
  heavy_after_heavy    P(next heavy | heavy); heavy = areal rainfall > observed p90 (catalogue)
  heavy_next_le72h     P(next item heavy AND dry gap <= 72 h | heavy)          [auxiliary]
  heavy_wait_median_h  median dry hours from a heavy item to the next heavy item [auxiliary]
  heavy_wait_le72h     share of those waits <= 72 h                             [auxiliary]

Uncertainty
  sim: member bootstrap, 1000 resamples of the 100 members -> 5-95 % of the ensemble value;
       equal-length band: 1000 draws of 24 members -> 5-95 %, and whether the observed value lies in it
  obs: year-block bootstrap, 1000 resamples of the 24 years (pairs belong to the year of the first item)
  differences R3-R4, R3-R7: independent member bootstraps of the two runs -> 5-95 % of the difference
Output: audit/revision/results/dep_bootstrap.csv, dep_bootstrap_diff.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))
import ensemble_eval as EE  # noqa: E402

PROJ = {"amazon": "amazon_gap12", "saudi": "saudi_v3", "europe": "europe_v3"}
RUNDIR = {"R0": ROOT / "audit/revision/runs_fast", "R3": ROOT / "audit/revision/runs_fast",
          "R4": ROOT / "audit/revision/runs_fast", "R7": ROOT / "audit/revision/runs_r7"}
OUT = ROOT / "audit/revision/results"
import os
NCELL, NB = 900, int(os.environ.get("NB", 1000))
STATS = ["rain_spearman", "duration_spearman", "heavy_after_heavy", "heavy_next_le72h",
         "heavy_wait_median_h", "heavy_wait_le72h"]


def unit_arrays(df, rain, start, end_excl, group):
    """Per group (member or year): consecutive-pair arrays and heavy waits."""
    out = {}
    for k, g in df.groupby(group):
        g = g.sort_values(start)
        r = rain(g); d = g["duration_hours"].to_numpy(float)
        s = pd.to_datetime(g[start]).values; e = end_excl(g)
        gap = (s[1:] - e[:-1]) / np.timedelta64(1, "h")
        out[k] = dict(ra=r[:-1], rb=r[1:], da=d[:-1], db=d[1:], gap=gap, r=r, s=s, e=e)
    return out


def stats_from(units, keys, u):
    ra = np.concatenate([units[k]["ra"] for k in keys]); rb = np.concatenate([units[k]["rb"] for k in keys])
    da = np.concatenate([units[k]["da"] for k in keys]); db = np.concatenate([units[k]["db"] for k in keys])
    gp = np.concatenate([units[k]["gap"] for k in keys])
    ha, hb = ra > u, rb > u
    waits = []
    for k in keys:
        x = units[k]; h = np.flatnonzero(x["r"] > u)
        if len(h) > 1:
            waits.append((x["s"][h[1:]] - x["e"][h[:-1]]) / np.timedelta64(1, "h"))
    w = np.concatenate(waits) if waits else np.array([np.nan])
    return {"rain_spearman": float(spearmanr(ra, rb)[0]), "duration_spearman": float(spearmanr(da, db)[0]),
            "heavy_after_heavy": float(hb[ha].mean()) if ha.any() else np.nan,
            "heavy_next_le72h": float((hb & (gp <= 72))[ha].mean()) if ha.any() else np.nan,
            "heavy_wait_median_h": float(np.nanmedian(w)), "heavy_wait_le72h": float(np.nanmean(w <= 72)),
            "n_pairs": int(len(ra)), "n_heavy_first": int(ha.sum())}


rows, boots = [], {}
rng = np.random.default_rng(20261214)
for region, proj in PROJ.items():
    cat = EE._find_typed_catalog(ROOT / "projects" / proj).sort_values("start_time").reset_index(drop=True)
    u = float(np.percentile(cat["total_volume"] / NCELL, 90))
    cat = cat.assign(_year=pd.to_datetime(cat["start_time"]).dt.year, _all=0)
    ev_end = lambda g: pd.to_datetime(g["end_time"]).values + np.timedelta64(1, "h")  # noqa: E731
    # observed: pairs over the continuous record; year blocks for the bootstrap
    whole = unit_arrays(cat, lambda g: (g["total_volume"] / NCELL).to_numpy(float), "start_time", ev_end, "_all")
    o = stats_from(whole, [0], u)
    yr = cat["_year"].to_numpy()
    # pair arrays tagged by the year of the first event, for the block bootstrap
    w0 = whole[0]; pair_year = yr[:-1]
    heavy_idx = np.flatnonzero(w0["r"] > u)
    def obs_boot(years):
        sel = np.concatenate([np.flatnonzero(pair_year == y) for y in years])
        ra, rb, da, db, gp = w0["ra"][sel], w0["rb"][sel], w0["da"][sel], w0["db"][sel], w0["gap"][sel]
        ha, hb = ra > u, rb > u
        hw_from = heavy_idx[:-1]; hw_wait = (w0["s"][heavy_idx[1:]] - w0["e"][heavy_idx[:-1]]) / np.timedelta64(1, "h")
        wsel = np.concatenate([np.flatnonzero(yr[hw_from] == y) for y in years])
        w = hw_wait[wsel] if len(wsel) else np.array([np.nan])
        return {"rain_spearman": spearmanr(ra, rb)[0], "duration_spearman": spearmanr(da, db)[0],
                "heavy_after_heavy": hb[ha].mean() if ha.any() else np.nan,
                "heavy_next_le72h": (hb & (gp <= 72))[ha].mean() if ha.any() else np.nan,
                "heavy_wait_median_h": np.nanmedian(w), "heavy_wait_le72h": np.nanmean(w <= 72)}
    uy = np.unique(yr)
    ob = [obs_boot(rng.choice(uy, len(uy))) for _ in range(NB)]
    for k in STATS:
        a = np.array([b[k] for b in ob], float)
        rows.append(dict(region=region, run="obs", level="catalogue", stat=k, value=o[k],
                         ci_lo=np.nanpercentile(a, 5), ci_hi=np.nanpercentile(a, 95), n_pairs=o["n_pairs"],
                         n_heavy_first=o["n_heavy_first"], u_mm=u))
    for run, base in RUNDIR.items():
        d = base / f"{region}_{run}" / "members"
        if not (d / "tokens.parquet").exists():
            continue
        tok = pd.read_parquet(d / "tokens.parquet"); ev = pd.read_parquet(d / "events.parquet")
        levels = {"token": unit_arrays(tok, lambda g: g["areal_depth_mm"].to_numpy(float), "start_time",
                                       lambda g: pd.to_datetime(g["end_time"]).values, "member"),
                  "event": unit_arrays(ev, lambda g: (g["total_volume"] / NCELL).to_numpy(float), "start_time",
                                       ev_end, "member")}
        for lvl, units in levels.items():
            keys = sorted(units)
            full = stats_from(units, keys, u)
            mb = [stats_from(units, list(rng.choice(keys, len(keys))), u) for _ in range(NB)]
            eq = [stats_from(units, list(rng.choice(keys, 24)), u) for _ in range(NB)]
            boots[(region, run, lvl)] = mb
            for k in STATS:
                a = np.array([b[k] for b in mb], float); q = np.array([b[k] for b in eq], float)
                lo, hi = np.nanpercentile(q, [5, 95])
                rows.append(dict(region=region, run=run, level=lvl, stat=k, value=full[k],
                                 ci_lo=np.nanpercentile(a, 5), ci_hi=np.nanpercentile(a, 95),
                                 band24_lo=lo, band24_hi=hi,
                                 obs=o[k] if lvl == "event" else np.nan,
                                 obs_in_band24=bool(lo <= o[k] <= hi) if lvl == "event" else None,
                                 n_pairs=full["n_pairs"], n_heavy_first=full["n_heavy_first"], u_mm=u))

res = pd.DataFrame(rows); res.to_csv(OUT / "dep_bootstrap.csv", index=False)
diff_rows = []
for region in PROJ:
    for a_run, b_run in (("R3", "R4"), ("R3", "R7"), ("R0", "R3")):
        for lvl in ("token", "event"):
            if (region, a_run, lvl) not in boots or (region, b_run, lvl) not in boots:
                continue
            A, B = boots[(region, a_run, lvl)], boots[(region, b_run, lvl)]
            for k in STATS:
                dd = np.array([x[k] for x in A], float) - np.array([y[k] for y in B], float)
                va = res[(res.region == region) & (res.run == a_run) & (res.level == lvl) & (res.stat == k)].value.iloc[0]
                vb = res[(res.region == region) & (res.run == b_run) & (res.level == lvl) & (res.stat == k)].value.iloc[0]
                lo, hi = np.nanpercentile(dd, [5, 95])
                diff_rows.append(dict(region=region, comparison=f"{a_run}-{b_run}", level=lvl, stat=k,
                                      diff=va - vb, ci_lo=lo, ci_hi=hi, excludes_zero=bool(lo > 0 or hi < 0)))
dfd = pd.DataFrame(diff_rows); dfd.to_csv(OUT / "dep_bootstrap_diff.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print(res.round(4).to_string(index=False))
print(dfd.round(4).to_string(index=False))
