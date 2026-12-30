#!/usr/bin/env python
"""X6 quality-control sensitivity (author decision 2026-12-14: option A, the main
analysis keeps the original IMERG record; this is a sensitivity analysis only).

QC rule (applied mechanically to the processed hourly record of each region):
    a cell-hour is flagged when its value is >= 50 mm/h AND at most 2 cells of
    the 5 x 5 window centred on it (itself included) exceed 0.1 mm/h in that hour.
    Flagged values are set to 0 (their neighbourhood is dry).
The raw-data check (notes/X6_summary.md) motivates the rule; the rule itself
needs only the processed record.

Reports for Saudi Arabia (the only region with flags, checked here):
  - flagged cell-hours of every region
  - annual rainfall and wet fraction, before / after
  - grid-cell annual maxima at 1, 3, 6, 12, 24, 48 h: which (cell, year) change
  - the full IDF comparison (idf_core = diag_idf procedure) against the paper's
    synthetic ensemble (projects/saudi_v3/idf/annual_maxima.npz), before / after
  - design templates: pool sources eligible under the old ceiling (record max
    cell) and the QC ceiling; the saved templates re-judged against the QC
    ceiling; templates re-screened and regenerated with the QC ceiling
Writes audit/revision/x6/sens_*.csv and sens_summary.json. Nothing in projects/
is written.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import ensemble_eval as ee  # noqa: E402
import idf_core  # noqa: E402
from rainforge_core.evaluation import annual_maxima, fit_pot, per_event_peaks, rl_from_pot  # noqa: E402
from rainforge_core.generation import (  # noqa: E402
    AugmentationConfig, DesignStormConfig, TranspositionConfig, build_climatology_mask_from_record,
    synthesize_design_storms)
from rainforge_core.retrieval import TailConfig, build_tail_pool  # noqa: E402

OUT = ROOT / "audit/revision/x6"
PROJ = {"amazon": "amazon_gap12", "saudi": "saudi_v3", "europe": "europe_v3"}
HI, WIN, MAXWET = 50.0, 2, 2


def qc_flags(vals: np.ndarray) -> np.ndarray:
    """Boolean mask of flagged cell-hours (rule in the module docstring)."""
    v = np.nan_to_num(vals, nan=0.0)
    flags = np.zeros(v.shape, dtype=bool)
    for t, y, x in zip(*np.nonzero(v >= HI)):
        w = v[t, max(y - WIN, 0):y + WIN + 1, max(x - WIN, 0):x + WIN + 1]
        if int((w > 0.1).sum()) <= MAXWET:
            flags[t, y, x] = True
    return flags


summary, flag_rows = {}, []
obs_by = {}
for region, proj in PROJ.items():
    obs = ee._load_obs(ROOT / "projects" / proj).load()
    f = qc_flags(obs.values)
    obs_by[region] = (obs, f)
    for t, y, x in zip(*np.nonzero(f)):
        flag_rows.append(dict(region=region, time=str(pd.Timestamp(obs.time.values[t])), y=int(y), x=int(x),
                              lat=float(obs.y.values[y]) if "y" in obs.dims else None,
                              lon=float(obs.x.values[x]) if "x" in obs.dims else None,
                              value_mm_per_h=float(obs.values[t, y, x])))
    summary[f"{region}_n_flagged"] = int(f.sum())
pd.DataFrame(flag_rows).to_csv(OUT / "sens_flagged_cellhours.csv", index=False)
print(pd.DataFrame(flag_rows).to_string(index=False))

# ── Saudi: before / after ────────────────────────────────────────────────────
obs, f = obs_by["saudi"]
qc = obs.copy(data=np.where(f, 0.0, obs.values).astype(obs.dtype))
years = pd.to_datetime(obs.time.values).year.to_numpy()
n_years = len(np.unique(years))
recs = []
for lab, da in (("original", obs), ("qc", qc)):
    v = np.nan_to_num(da.values, nan=0.0)
    dm = v.mean(axis=(1, 2))
    recs.append(dict(version=lab, annual_rain_mm=float(dm.mean() * 8766.0),
                     annual_rain_2020_mm=float(dm[years == 2020].sum()),
                     wet_fraction=float((v > 0.1).mean()), max_cell_mm_per_h=float(v.max())))
clim = pd.DataFrame(recs)
clim.to_csv(OUT / "sens_climate.csv", index=False)
print(clim.to_string(index=False))

am0 = annual_maxima(obs, idf_core.DURATIONS, areal=False)
am1 = annual_maxima(qc, idf_core.DURATIONS, areal=False)
amrows = []
for d in idf_core.DURATIONS:
    a0 = np.asarray(am0[d]).reshape(n_years, -1); a1 = np.asarray(am1[d]).reshape(n_years, -1)
    ch = np.argwhere(a0 != a1)
    for yi, c in ch:
        amrows.append(dict(duration_h=d, year=int(np.unique(years)[yi]), cell=int(c),
                           before_mm=float(a0[yi, c]), after_mm=float(a1[yi, c])))
am_changes = pd.DataFrame(amrows)
am_changes.to_csv(OUT / "sens_annual_maxima_changes.csv", index=False)
print(am_changes.to_string(index=False))

z = np.load(ROOT / "projects/saudi_v3/idf/annual_maxima.npz")
sim_am = {d: z[f"sim_{d}"] for d in idf_core.DURATIONS}
idf = {}
for lab, am in (("original", am0), ("qc", am1)):
    idf[lab] = idf_core.idf_compare(am, sim_am, n_years)
ref = json.loads((ROOT / "projects/saudi_v3/idf/idf_data.json").read_text())
check = max(abs(c["obs"] - ref["obs"][str(c["duration_h"])][str(c["T_yr"])]) for c in idf["original"]["cells"])
check24 = max(abs(c["sim24_mean"] - ref["sim24"][str(c["duration_h"])][str(c["T_yr"])][0]) for c in idf["original"]["cells"])
summary["idf_reproduces_paper_obs_max_abs_diff"] = check
summary["idf_reproduces_paper_sim24_mean_max_abs_diff"] = check24
cells = pd.DataFrame([dict(version=lab, **c) for lab in idf for c in idf[lab]["cells"]])
cells.to_csv(OUT / "sens_idf_cells.csv", index=False)
for lab in idf:
    summary[f"idf_{lab}"] = {k: v for k, v in idf[lab].items() if k != "cells"}
print(cells.pivot_table(index=["duration_h", "T_yr"], columns="version", values=["obs", "signed_err_pct"]).round(3).to_string())

# ── design templates ─────────────────────────────────────────────────────────
saved = json.loads((ROOT / "projects/exp_areal_evt.json").read_text())["saudi"]
project = ROOT / "projects" / PROJ["saudi"]
catalog = ee._find_typed_catalog(project)
event_paths = ee._build_event_paths(project)
d_ = saved["design"]; tr = saved["transposition"]
pool = build_tail_pool(catalog, TailConfig(threshold_quantile=0.95))
tcfg = TranspositionConfig(mode=tr["mode"], fill=tr["fill"], placement=tr["placement"],
                           climatology=tr["climatology"], min_retained_volume=tr["min_retained_volume"],
                           **tr["radius"])
acfg = AugmentationConfig(mode=d_["augmentation"]["mode"], symmetry=d_["augmentation"]["symmetry"],
                          warp=d_["augmentation"]["warp"])
ceil0 = float(np.nan_to_num(obs.values, nan=0.0).max())
ceil1 = float(np.nan_to_num(qc.values, nan=0.0).max())
old_rep = pd.read_csv(ROOT / "audit/rainforge_v1/replay/G_replay_templates.csv").query("region == 'saudi'")
design_rows = []
for lab, da, ceil in (("original", obs, ceil0), ("qc", qc, ceil1)):
    m = np.nan_to_num(da.mean(dim=["y", "x"]).values.astype(float), nan=0.0)
    t = pd.to_datetime(da["time"].values).to_numpy()
    peaks = per_event_peaks(m, t, catalog, 24)
    u, xi, sigma, lam = fit_pot(peaks, 0.95, n_years)
    mask = build_climatology_mask_from_record(da, tcfg)
    for T in (100, 1000):
        target = rl_from_pot(u, xi, sigma, lam, T)
        pm = pool.members
        ratio = target / pm["peak24_areal"].to_numpy(float)
        ok = (ratio <= d_["max_scale"]) & (ratio * pm["peak_intensity"].to_numpy(float) <= ceil)
        fields: list = []
        recs_, maps, summ = synthesize_design_storms(
            pool, event_paths, target,
            DesignStormConfig(n_templates=d_["n_templates"], max_scale=d_["max_scale"], seed=d_["seed"],
                              selection=d_["selection"]),
            transposition=tcfg, mask=mask, obs_max_cell=ceil, augmentation=acfg, fields=fields)
        peaks_final = np.array([float(np.nan_to_num(f_.values, nan=0.0).max()) for f_ in fields])
        old = old_rep[old_rep.T_nominal_yr == T]["indep_final_max_hourly_cell_mm_per_h"].to_numpy()
        design_rows.append(dict(
            version=lab, T_yr=T, ceiling_mm_per_h=ceil, target_areal_mm=target,
            n_pool=len(pm), n_eligible_sources=int(ok.sum()), fallback_largest=bool(summ.get("fallback_largest")),
            distinct_sources=len({int(r["event_id"]) for r in recs_}),
            templates_exceeding_ceiling=int((peaks_final > ceil).sum()),
            max_final_peak_mm_per_h=float(peaks_final.max()),
            median_scale_factor=float(np.median([r["scale_factor"] for r in recs_])),
            saved_templates_exceeding_this_ceiling=int((old > ceil).sum()),
            template_event_ids=" ".join(str(int(r["event_id"])) for r in recs_)))
        print(lab, T, "done", flush=True)
design = pd.DataFrame(design_rows)
design.to_csv(OUT / "sens_design_templates.csv", index=False)
print(design.drop(columns="template_event_ids").to_string(index=False))
summary["rule"] = (f"flag a cell-hour if value >= {HI} mm/h and at most {MAXWET} cells of the "
                   f"{2 * WIN + 1}x{2 * WIN + 1} window (itself included) exceed 0.1 mm/h; set it to 0")
(OUT / "sens_summary.json").write_text(json.dumps(summary, indent=2, default=float) + "\n")
print(json.dumps(summary, indent=2, default=float))
