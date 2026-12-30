#!/usr/bin/env python
"""IDF of R0 / R3 / R5 / R6 (all regions), diag_idf procedure (idf_core).

Synthetic annual maxima: runs_x1/<region>_<run>/members/annual_maxima.npz.
Observed: the project's record (original IMERG, author decision A).
Check: R0's saved maxima must equal projects/<proj>/idf/annual_maxima.npz
(the paper's ensemble) and R0's comparison must reproduce idf_data.json.
Writes audit/revision/results_x1/idf_cells.csv and idf_summary.csv.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import idf_core  # noqa: E402

ROOT = idf_core.ROOT
PROJ = {"amazon": "amazon_gap12", "saudi": "saudi_v3", "europe": "europe_v3"}
RUNS = sys.argv[1:] or ["R0", "R3", "R5", "R6"]
# R7: IDF_RUNBASE=audit/revision/runs_r7 IDF_OUT=audit/revision/results_r7 idf_runs.py R7
RUNBASE = ROOT / os.environ.get("IDF_RUNBASE", "audit/revision/runs_x1")
OUT = ROOT / os.environ.get("IDF_OUT", "audit/revision/results_x1")
cells, summ = [], []
for region, proj in PROJ.items():
    paper = np.load(ROOT / "projects" / proj / "idf/annual_maxima.npz")
    obs_am = {d: paper[f"obs_{d}"].ravel() for d in idf_core.DURATIONS}
    n_years = paper["obs_1"].shape[0]
    ref = json.loads((ROOT / "projects" / proj / "idf/idf_data.json").read_text())
    for run in RUNS:
        z = np.load(RUNBASE / f"{region}_{run}/members/annual_maxima.npz")
        sim = {d: z[f"sim_{d}"].astype(float) for d in idf_core.DURATIONS}
        row = dict(region=region, run=run)
        if run == "R0":
            row["R0_maxima_equal_paper"] = bool(all(np.allclose(sim[d], paper[f"sim_{d}"], rtol=0, atol=1e-4)
                                                    for d in idf_core.DURATIONS))
            sim = {d: paper[f"sim_{d}"] for d in idf_core.DURATIONS}      # exact paper values
        r = idf_core.idf_compare(obs_am, sim, n_years)
        if run == "R0":
            row["R0_reproduces_paper_median_signed_err"] = abs(r["median_signed_err_pct_24yr"] - ref["median_signed_err_pct_24yr"]) < 1e-9
        row.update({k: v for k, v in r.items() if k != "cells"})
        errs = pd.DataFrame(r["cells"])
        row["max_signed_err_pct"] = float(errs.signed_err_pct.max())
        row["min_signed_err_pct"] = float(errs.signed_err_pct.min())
        row["n_positive_bias"] = int((errs.signed_err_pct > 0).sum())
        summ.append(row)
        for c in r["cells"]:
            cells.append(dict(region=region, run=run, **c))
        print(row, flush=True)
pd.DataFrame(cells).to_csv(OUT / "idf_cells.csv", index=False)
pd.DataFrame(summ).to_csv(OUT / "idf_summary.csv", index=False)
