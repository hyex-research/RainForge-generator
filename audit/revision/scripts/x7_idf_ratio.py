"""X7 post: 48-h / 24-h annual-maximum ratio per grid cell and year.

A ratio of exactly 2 means the cell's 48-h annual maximum is two identical
24-h totals, i.e. the same daily field placed on two consecutive days. The
script reports, for the observed record and for every X7 run with the
upper-tail rule (plus R3 and Naive), the share of cell-years with
|ratio - 2| < 0.01, the share above 1.8, and the median and 90th percentile.

Inputs: the same annual-maxima files as x7_idf.py.
Output: audit/revision/results_x7/idf_ratio48.csv
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

import x7_idf as X

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "audit/revision/results_x7/idf_ratio48.csv"
RUNS = (["R3", "naive", "tailmode_tail", "tailmode_all"]
        + [f"tsens_{v}" for v in ("noshift", "novariants", "nomag", "alpha15nomag",
                                   "independent", "climoff")]
        + ["x8_hourly", "x8_geomoff_day", "x8_geomoff_hourly"])


def stats(am48: np.ndarray, am24: np.ndarray) -> dict:
    r = (np.asarray(am48, float) / np.maximum(np.asarray(am24, float), 1e-9)).ravel()
    return dict(n_cell_years=r.size, share_exact2_pct=100 * float(np.mean(np.abs(r - 2) < 0.01)),
                share_gt18_pct=100 * float(np.mean(r > 1.8)),
                median=float(np.median(r)), p90=float(np.quantile(r, 0.9)))


def main() -> None:
    rows = []
    for region, proj in X.PROJ.items():
        o = np.load(ROOT / "projects" / proj / "idf/annual_maxima.npz")
        rows.append(dict(region=region, run="observed", **stats(o["obs_48"], o["obs_24"])))
        for run in RUNS:
            p = (ROOT / f"audit/revision/runs_x1/{region}_R3/members/annual_maxima.npz" if run == "R3"
                 else X.RUNS / f"{region}_{run}/members/annual_maxima.npz")
            z = np.load(p)
            rows.append(dict(region=region, run=run, **stats(z["sim_48"], z["sim_24"])))
    df = pd.DataFrame(rows)
    df.to_csv(OUT, index=False)
    with pd.option_context("display.width", 200, "display.max_rows", 100):
        print(df.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
