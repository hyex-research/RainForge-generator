#!/usr/bin/env python
"""Adjacent-event dependence, in sample and out of sample (X7), with resampling uncertainty.

Statistics and levels as dep_bootstrap.py (pairs of consecutive items within one member, or
within the continuous observed record):
  rain_spearman, duration_spearman, heavy_after_heavy (P(next heavy | heavy)),
  heavy_next_le72h, heavy_wait_median_h, heavy_wait_le72h; heavy = areal rainfall > u.
In sample: R3 (Full) and R4 (No type transitions), official runs; observed = the adopted
  catalogue (24 years); u = its 90th percentile.
Out of sample: the four CV folds pooled. Synthetic = cv<k>_full / cv<k>_notrans (100 members of
  one year each, trained without the fold's years); observed = events re-extracted from the
  withheld years with the project's extraction settings (as ensemble_eval --obs); u_k = the
  90th percentile of fold k's training catalogue (the model never sees the withheld years).
Uncertainty (1000 resamples, stratified by fold out of sample):
  synthetic: member bootstrap -> 5-95 %; equal-length band: as many members as observed years
  (24 in sample; 6 per fold out of sample) -> 5-95 %, and whether the observed value lies in it;
  observed: year-block bootstrap; differences Full - No transitions: independent bootstraps.
Writes audit/revision/results_x7/dependence.csv and dependence_diff.csv.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))
import ensemble_eval as EE  # noqa: E402
from rainforge_core.events import EventExtractionConfig, extract_events  # noqa: E402

PROJ = {"amazon": "amazon_gap12", "saudi": "saudi_v3", "europe": "europe_v3"}
OFFICIAL = ROOT / "audit/revision/runs"
RUNS = ROOT / "audit/revision/runs_x7"
OUT = ROOT / "audit/revision/results_x7"
FOLDS = [(2001, 2006), (2007, 2012), (2013, 2018), (2019, 2024)]
NCELL, NB = 900, int(os.environ.get("NB", 1000))
STATS = ["rain_spearman", "duration_spearman", "heavy_after_heavy", "heavy_next_le72h",
         "heavy_wait_median_h", "heavy_wait_le72h"]
HOUR = np.timedelta64(1, "h")


def units_of(df: pd.DataFrame, rain, end_excl, group, u: float, stratum=0) -> dict:
    """Per unit (member, or observed year): consecutive pairs, heavy flags and heavy waits."""
    out = {}
    for k, g in df.groupby(group):
        g = g.sort_values("start_time")
        r = rain(g)
        d = g["duration_hours"].to_numpy(float)
        s = pd.to_datetime(g["start_time"]).values
        e = end_excl(g)
        h = np.flatnonzero(r > u)
        out[(stratum, k)] = dict(ra=r[:-1], rb=r[1:], da=d[:-1], db=d[1:],
                                 gap=(s[1:] - e[:-1]) / HOUR, ha=r[:-1] > u, hb=r[1:] > u,
                                 wait=(s[h[1:]] - e[h[:-1]]) / HOUR)
    return out


def obs_units(cat: pd.DataFrame, u: float, stratum=0) -> dict:
    """Observed record: pairs over the continuous record, each belonging to the year of its first
    event (so a year-block bootstrap keeps the pairs that straddle New Year)."""
    cat = cat.sort_values("start_time").reset_index(drop=True)
    r = (cat["total_volume"] / NCELL).to_numpy(float)
    d = cat["duration_hours"].to_numpy(float)
    s = pd.to_datetime(cat["start_time"]).values
    e = pd.to_datetime(cat["end_time"]).values + HOUR
    yr = pd.to_datetime(cat["start_time"]).dt.year.to_numpy()
    h = np.flatnonzero(r > u)
    wait = (s[h[1:]] - e[h[:-1]]) / HOUR
    out = {}
    for y in np.unique(yr):
        p = np.flatnonzero(yr[:-1] == y)
        w = np.flatnonzero(yr[h[:-1]] == y)
        out[(stratum, int(y))] = dict(ra=r[p], rb=r[p + 1], da=d[p], db=d[p + 1],
                                      gap=(s[p + 1] - e[p]) / HOUR, ha=r[p] > u, hb=r[p + 1] > u,
                                      wait=wait[w])
    return out


def stats(units: dict, keys) -> dict:
    cat = {f: np.concatenate([units[k][f] for k in keys]) for f in
           ("ra", "rb", "da", "db", "gap", "ha", "hb", "wait")}
    ha, hb, w = cat["ha"], cat["hb"], cat["wait"]
    return {"rain_spearman": float(spearmanr(cat["ra"], cat["rb"])[0]),
            "duration_spearman": float(spearmanr(cat["da"], cat["db"])[0]),
            "heavy_after_heavy": float(hb[ha].mean()) if ha.any() else np.nan,
            "heavy_next_le72h": float((hb & (cat["gap"] <= 72))[ha].mean()) if ha.any() else np.nan,
            "heavy_wait_median_h": float(np.median(w)) if w.size else np.nan,
            "heavy_wait_le72h": float(np.mean(w <= 72)) if w.size else np.nan,
            "n_pairs": int(len(cat["ra"])), "n_heavy_first": int(ha.sum())}


def boot(units: dict, rng, n_per_stratum: dict | None = None) -> list[dict]:
    """Stratified resampling of units; n_per_stratum None = as many as there are."""
    strata = {}
    for k in units:
        strata.setdefault(k[0], []).append(k)
    res = []
    for _ in range(NB):
        keys = []
        for s, ks in strata.items():
            n = len(ks) if n_per_stratum is None else n_per_stratum[s]
            keys += [ks[i] for i in rng.integers(0, len(ks), n)]
        res.append(stats(units, keys))
    return res


def q(vals, k):
    a = np.array([v[k] for v in vals], float)
    return np.nanpercentile(a, 5), np.nanpercentile(a, 95)


def sim_units(members: Path, u_of, stratum=0) -> dict:
    tok = pd.read_parquet(members / "tokens.parquet")
    ev = pd.read_parquet(members / "events.parquet")
    return {"token": units_of(tok, lambda g: g["areal_depth_mm"].to_numpy(float),
                              lambda g: pd.to_datetime(g["end_time"]).values, "member", u_of, stratum),
            "event": units_of(ev, lambda g: (g["total_volume"] / NCELL).to_numpy(float),
                              lambda g: pd.to_datetime(g["end_time"]).values + HOUR, "member", u_of,
                              stratum)}


def heldout_catalog(region: str, k: int) -> pd.DataFrame:
    y1, y2 = FOLDS[k]
    obs = EE.load_reference_obs(ROOT / f"data/processed/{region}_hourly.nc", f"{y1}-{y2}")
    ex = json.loads((ROOT / f"projects/{region}_cv{k + 1}/project.json").read_text())["extraction"]
    cfg = EventExtractionConfig(threshold=ex.get("threshold", 0.1),
                                wet_fraction_threshold=ex.get("wet_fraction_threshold", 0.0),
                                min_duration_hours=ex.get("min_duration_hours", 1),
                                max_gap_hours=ex.get("max_gap_hours", 2),
                                min_total_volume=ex.get("min_total_volume", 0.0))
    return extract_events(obs, config=cfg).to_dataframe()


def main():
    rng = np.random.default_rng(20261214)
    rows, diffs = [], []
    for region, proj in PROJ.items():
        # ── in sample ──
        cat = EE._find_typed_catalog(ROOT / "projects" / proj)
        u = float(np.percentile(cat["total_volume"] / NCELL, 90))
        ou = obs_units(cat, u)
        o = stats(ou, list(ou))
        ob = boot(ou, rng)
        n_obs = {0: len(ou)}
        for kk in STATS:
            lo, hi = q(ob, kk)
            rows.append(dict(region=region, setting="in_sample", run="obs", level="event", stat=kk,
                             value=o[kk], ci_lo=lo, ci_hi=hi, n_pairs=o["n_pairs"],
                             n_heavy_first=o["n_heavy_first"]))
        sims = {run: sim_units(OFFICIAL / f"{region}_{run}" / "members", u) for run in ("R3", "R4")}
        add_runs(rows, diffs, region, "in_sample", sims, o, n_obs, rng, ("R3", "R4"))
        # ── out of sample: four folds pooled ──
        ou, sims = {}, {"cv_full": {"token": {}, "event": {}}, "cv_notrans": {"token": {}, "event": {}}}
        per_fold = []
        for k in range(4):
            tcat = EE._find_typed_catalog(ROOT / f"projects/{region}_cv{k + 1}")
            uk = float(np.percentile(tcat["total_volume"] / NCELL, 90))
            hc = heldout_catalog(region, k)
            fo = obs_units(hc, uk, stratum=k)
            ou.update(fo)
            for tag in ("full", "notrans"):
                d = RUNS / f"{region}_cv{k + 1}_{tag}" / "members"
                if not (d / "tokens.parquet").exists():
                    print(f"[dep] missing {d}")
                    continue
                su = sim_units(d, uk, stratum=k)
                for lvl in ("token", "event"):
                    sims[f"cv_{tag}"][lvl].update(su[lvl])
                fs = stats(su["event"], list(su["event"]))
                per_fold.append(dict(region=region, fold=k + 1, run=f"cv_{tag}", u_mm=uk,
                                     n_heldout_events=len(hc), **{f"obs_{s}": stats(fo, list(fo))[s] for s in STATS},
                                     **{s: fs[s] for s in STATS}))
        if not sims["cv_full"]["event"]:
            continue
        o = stats(ou, list(ou))
        ob = boot(ou, rng)
        n_obs = {k: sum(1 for kk in ou if kk[0] == k) for k in range(4)}
        for kk in STATS:
            lo, hi = q(ob, kk)
            rows.append(dict(region=region, setting="out_of_sample", run="obs", level="event", stat=kk,
                             value=o[kk], ci_lo=lo, ci_hi=hi, n_pairs=o["n_pairs"],
                             n_heavy_first=o["n_heavy_first"]))
        add_runs(rows, diffs, region, "out_of_sample", sims, o, n_obs, rng, ("cv_full", "cv_notrans"))
        pd.DataFrame(per_fold).to_csv(OUT / f"dependence_folds_{region}.csv", index=False)
    OUT.mkdir(parents=True, exist_ok=True)
    res, dfd = pd.DataFrame(rows), pd.DataFrame(diffs)
    res.to_csv(OUT / "dependence.csv", index=False)
    dfd.to_csv(OUT / "dependence_diff.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    show = res[res.stat.isin(["rain_spearman", "duration_spearman", "heavy_after_heavy"])]
    print(show.round(4).to_string(index=False))
    print(dfd.round(4).to_string(index=False))


def add_runs(rows, diffs, region, setting, sims, o, n_obs, rng, pair):
    boots = {}
    for run, levels in sims.items():
        for lvl, units in levels.items():
            if not units:
                continue
            full = stats(units, list(units))
            mb = boot(units, rng)
            eq = boot(units, rng, n_per_stratum=n_obs)
            boots[(run, lvl)] = mb
            for kk in STATS:
                lo, hi = q(mb, kk)
                blo, bhi = q(eq, kk)
                rows.append(dict(region=region, setting=setting, run=run, level=lvl, stat=kk,
                                 value=full[kk], ci_lo=lo, ci_hi=hi, band_eq_lo=blo, band_eq_hi=bhi,
                                 obs=o[kk] if lvl == "event" else np.nan,
                                 obs_in_band_eq=bool(blo <= o[kk] <= bhi) if lvl == "event" else None,
                                 n_pairs=full["n_pairs"], n_heavy_first=full["n_heavy_first"]))
    a, b = pair
    for lvl in ("token", "event"):
        if (a, lvl) not in boots or (b, lvl) not in boots:
            continue
        for kk in STATS:
            dd = (np.array([x[kk] for x in boots[(a, lvl)]], float)
                  - np.array([y[kk] for y in boots[(b, lvl)]], float))
            va = stats_value(rows, region, setting, a, lvl, kk)
            vb = stats_value(rows, region, setting, b, lvl, kk)
            lo, hi = np.nanpercentile(dd, [5, 95])
            diffs.append(dict(region=region, setting=setting, comparison=f"{a}-{b}", level=lvl, stat=kk,
                              diff=va - vb, ci_lo=lo, ci_hi=hi, excludes_zero=bool(lo > 0 or hi < 0)))


def stats_value(rows, region, setting, run, lvl, kk):
    for r in rows:
        if (r["region"], r["setting"], r["run"], r["level"], r["stat"]) == (region, setting, run, lvl, kk):
            return r["value"]
    return np.nan


if __name__ == "__main__":
    main()
