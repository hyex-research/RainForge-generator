"""X7 post: cross-validation coverage under two interval definitions.

The stored CV scores (ensemble_metrics.json, `sim_band`) compare the observed
statistic of the 6-year withheld record with the 5-95 % range of the 100
single-year members. An equal-length interval compares it with the 5-95 %
range of synthetic 6-year records instead. Here each 6-year record is the
mean of 6 members drawn with replacement (as the 24-year IDF records in
idf_core.py), 2000 replicates, rng seed 12345 for every run (so a run's band
does not depend on the order in which runs are processed).

Statistics: monthly climatology (12 months), diurnal occurrence (24 hours),
wet fraction. Per-member values come from members/member_stats.json, the
observed values from ensemble_metrics.json (`obs`).

Check: the single-year band recomputed from member_stats.json must equal the
stored `sim_band` (lo, hi) to rounding.

The same comparison is also made for the official in-sample R3 runs (audit/revision/runs/<region>_R3; 24 observed
years; 24-year records), for reference.

Outputs: audit/revision/results_x7/cv_bands.csv (one row per run and
statistic element) and cv_bands_summary.csv.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
RUNS = ROOT / "audit/revision/runs_x7"
OUT = ROOT / "audit/revision/results_x7"
REGIONS = ("amazon", "saudi", "europe")
SCHEMES = ("full", "notrans", "naive")
N_BOOT = 2000
STATS = {"monthly": "monthly_climatology", "diurnal": "diurnal_occurrence", "wet_fraction": "wet_fraction"}


def member_matrix(stats: dict, key: str) -> np.ndarray:
    vals = [np.atleast_1d(np.asarray(stats[m][key], float)) for m in sorted(stats, key=int)]
    return np.vstack(vals)


def bands(run: Path, n_years: int, seed: int = 12345) -> list[dict]:
    rng = np.random.default_rng(seed)
    met = json.loads((run / "ensemble_metrics.json").read_text())
    stats = json.loads((run / "members/member_stats.json").read_text())
    rows = []
    for name, key in STATS.items():
        M = member_matrix(stats, key)                      # members x elements
        obs = np.atleast_1d(np.asarray(met["distribution"][key]["obs"], float))
        stored = met["distribution"][key]["sim_band"]
        lo1, hi1 = np.percentile(M, [5, 95], axis=0)
        s_lo = np.atleast_1d(np.asarray(stored["lo"], float))
        s_hi = np.atleast_1d(np.asarray(stored["hi"], float))
        tol = 1e-6 + 1e-6 * np.abs(s_hi)
        check = bool(np.all(np.abs(lo1 - s_lo) <= tol) and np.all(np.abs(hi1 - s_hi) <= tol))
        idx = rng.integers(0, M.shape[0], size=(N_BOOT, n_years))
        rec = M[idx].mean(axis=1)                          # replicates x elements
        loN, hiN = np.percentile(rec, [5, 95], axis=0)
        for j in range(M.shape[1]):
            rows.append(dict(stat=name, element=j + (1 if name == "monthly" else 0), obs=obs[j],
                             member_lo=lo1[j], member_hi=hi1[j],
                             eq_lo=loN[j], eq_hi=hiN[j],
                             in_member=bool(lo1[j] <= obs[j] <= hi1[j]),
                             in_eq=bool(loN[j] <= obs[j] <= hiN[j]),
                             stored_band_reproduced=check))
    return rows


def main() -> None:
    rows = []
    for region in REGIONS:
        for k in range(1, 5):
            for scheme in SCHEMES:
                run = RUNS / f"{region}_cv{k}_{scheme}"
                n_years = 6
                for r in bands(run, n_years):
                    rows.append(dict(region=region, fold=k, scheme=scheme, n_years=n_years, **r))
        run = ROOT / f"audit/revision/runs/{region}_R3"
        for r in bands(run, 24):
            rows.append(dict(region=region, fold=0, scheme="in_sample_R3", n_years=24, **r))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "cv_bands.csv", index=False)
    print("stored single-year bands reproduced:", bool(df.stored_band_reproduced.all()))

    g = df.groupby(["region", "scheme", "stat"])
    summ = g.agg(n=("in_member", "size"), in_member=("in_member", "sum"), in_eq=("in_eq", "sum")).reset_index()
    summ["n_folds"] = df.groupby(["region", "scheme", "stat"]).fold.nunique().values
    summ.to_csv(OUT / "cv_bands_summary.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_rows", 200):
        print(summ.to_string(index=False))
        wf = df[df.stat == "wet_fraction"][["region", "fold", "scheme", "obs", "member_lo", "member_hi",
                                            "eq_lo", "eq_hi", "in_member", "in_eq"]]
        print(wf.round(5).to_string(index=False))
        miss = df[(df.stat == "monthly") & (df.scheme == "full") & ~df.in_eq]
        print("Full months outside the equal-length band:")
        print(miss[["region", "fold", "element", "obs", "eq_lo", "eq_hi", "member_lo", "member_hi"]]
              .round(5).to_string(index=False))


if __name__ == "__main__":
    main()
