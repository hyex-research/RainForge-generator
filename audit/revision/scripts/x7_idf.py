#!/usr/bin/env python
"""X7 IDF: the diag_idf comparison (idf_core) for every X7 run with a member store, and R3.

Synthetic annual maxima: <run>/members/annual_maxima.npz (100 members, per cell).
Observed: the 24-year record's maxima in projects/<project>/idf/annual_maxima.npz: the adopted
project for every 3-degree run (all share the IMERG record), expA_<region><side> for the domains.
R3: audit/revision/runs_x1/<region>_R3 (the replay with member stores; its IDF is results_x1's).
Writes audit/revision/results_x7/idf_summary.csv and idf_cells.csv.

  python audit/revision/scripts/x7_idf.py [--jobs 4]
"""
from __future__ import annotations

import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
ROOT = Path(__file__).resolve().parents[3]
RUNS = ROOT / "audit/revision/runs_x7"
OUT = ROOT / "audit/revision/results_x7"
PROJ = {"amazon": "amazon_gap12", "saudi": "saudi_v3", "europe": "europe_v3"}
X7_RUNS = (["naive", "abl_nomonth", "abl_nocouple", "abl_nosnap",
            "sens_g6", "sens_g24", "sens_k5", "sens_k12", "dom6", "dom9",
            "tailmode_tail", "tailmode_all"]
           + [f"tsens_{v}" for v in ("noshift", "novariants", "nomag", "alpha15nomag",
                                    "independent", "climoff")]
           + [f"x8_{v}" for v in ("hourly", "geomoff_day", "geomoff_hourly")])
PHI_RUNS = {"amazon": ["sens_phi005", "sens_phi015"], "saudi": ["sens_phi005", "sens_phi010"],
            "europe": ["sens_phi005", "sens_phi010"]}


def one(task):
    region, run, sim_path, obs_proj = task
    import idf_core
    paper = np.load(ROOT / "projects" / obs_proj / "idf/annual_maxima.npz")
    obs_am = {d: paper[f"obs_{d}"].ravel() for d in idf_core.DURATIONS}
    n_years = paper["obs_1"].shape[0]
    z = np.load(sim_path)
    sim = {d: z[f"sim_{d}"].astype(float) for d in idf_core.DURATIONS}
    r = idf_core.idf_compare(obs_am, sim, n_years)
    errs = pd.DataFrame(r["cells"])
    row = dict(region=region, run=run, obs_project=obs_proj, n_obs_years=n_years,
               **{k: v for k, v in r.items() if k != "cells"},
               max_signed_err_pct=float(errs.signed_err_pct.max()),
               min_signed_err_pct=float(errs.signed_err_pct.min()),
               n_positive_bias=int((errs.signed_err_pct > 0).sum()))
    cells = [dict(region=region, run=run, **c) for c in r["cells"]]
    return row, cells


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args()
    tasks = []
    for region, proj in PROJ.items():
        tasks.append((region, "R3", ROOT / f"audit/revision/runs_x1/{region}_R3/members/annual_maxima.npz", proj))
        for run in X7_RUNS + PHI_RUNS[region]:
            p = RUNS / f"{region}_{run}/members/annual_maxima.npz"
            if not p.exists():
                print(f"[idf] missing {p.relative_to(ROOT)}; skipped")
                continue
            obs_proj = f"expA_{region}{run[3:]}" if run.startswith("dom") else proj
            tasks.append((region, run, p, obs_proj))
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    with ProcessPoolExecutor(a.jobs) as ex:
        res = list(ex.map(one, tasks))
    OUT.mkdir(parents=True, exist_ok=True)
    summ = pd.DataFrame([r for r, _ in res])
    summ.to_csv(OUT / "idf_summary.csv", index=False)
    pd.DataFrame([c for _, cs in res for c in cs]).to_csv(OUT / "idf_cells.csv", index=False)
    pd.set_option("display.width", 200)
    print(summ[["region", "run", "in_band_frac_24yr", "median_abs_err_pct_24yr",
                "median_signed_err_pct_24yr", "n_positive_bias"]].to_string(index=False))
    # R3 must reproduce results_x1 (same maxima, same procedure)
    x1 = pd.read_csv(ROOT / "audit/revision/results_x1/idf_summary.csv").set_index(["region", "run"])
    for region in PROJ:
        a_ = summ[(summ.region == region) & (summ.run == "R3")].iloc[0]
        b_ = x1.loc[(region, "R3")]
        ok = all(abs(a_[k] - b_[k]) < 1e-12 for k in ("in_band_frac_24yr", "median_abs_err_pct_24yr",
                                                       "median_signed_err_pct_24yr"))
        print(f"[check] {region} R3 reproduces results_x1: {ok}")


if __name__ == "__main__":
    main()
