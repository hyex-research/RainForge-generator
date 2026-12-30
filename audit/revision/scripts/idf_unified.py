#!/usr/bin/env python
"""IDF summaries in one format for every run (30 cells = 6 durations x 5 return periods).

  median_signed_pct   median of (sim24 mean - obs) / obs * 100   (the round-3 "+0.28 / +10.29 / +1.93")
  median_abs_pct      median of |...|                            (the manuscript "0.63 / 10.29 / 2.09")
  max_abs_pct         largest |...|
  n_positive          cells with a positive signed error (of 30)
  in_band             cells whose observed value lies in the 24-year equal-length interval (of 30)

Inputs: results_x1/idf_cells.csv (R0, R3, R5, R6), results_r7/idf_cells.csv (R7, when present),
        x6/sens_idf_cells.csv (Saudi, v5 synthetic, observed side original vs QC)
Output: results_r7/idf_unified.csv, idf_unified_by_duration.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
REV = ROOT / "audit/revision"
parts = [pd.read_csv(REV / "results_x1/idf_cells.csv")]
if (REV / "results_r7/idf_cells.csv").exists():
    parts.append(pd.read_csv(REV / "results_r7/idf_cells.csv"))
x6 = pd.read_csv(REV / "x6/sens_idf_cells.csv")
x6 = x6.assign(region="saudi", run="R0 (v5) obs " + x6["version"]).drop(columns="version")
parts.append(x6)
cells = pd.concat(parts, ignore_index=True)


def summ(g):
    e = g["signed_err_pct"].to_numpy(float)
    return pd.Series({"median_signed_pct": np.median(e), "median_abs_pct": np.median(np.abs(e)),
                      "max_abs_pct": np.max(np.abs(e)), "n_positive": int((e > 0).sum()),
                      "in_band": int(g["obs_in_sim24"].astype(bool).sum()), "n_cells": len(g)})


out = cells.groupby(["region", "run"], sort=False).apply(summ, include_groups=False).reset_index()
out.to_csv(REV / "results_r7/idf_unified.csv", index=False)
bd = cells.pivot_table(index=["region", "duration_h"], columns="run", values="signed_err_pct", aggfunc="median")
bd.to_csv(REV / "results_r7/idf_unified_by_duration.csv")
pd.set_option("display.width", 200)
print(out.round(2).to_string(index=False))
print(bd.round(2).to_string())
