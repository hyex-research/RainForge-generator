"""Full ensemble scores of the official R0-R4 runs (audit/revision/runs/).

Checks first:
  * every official member set equals the runs_fast member set (tokens, events, hourly);
  * official R0 scores equal the v5 paper evaluation (projects/*/evaluation/ensemble_n100).
Then writes results/official_scores_R0_R4.csv (long) and results/official_scores_R0_R4_wide.csv
(mean [5-95% member range] per score, run in columns) plus the distance of each run to R0 in
units of the R0 member-range half width.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
REV = ROOT / "audit" / "revision"
PAPER = {"amazon": "amazon_gap12", "saudi": "saudi_v3", "europe": "europe_v3"}
RUNS = ["R0", "R1", "R2", "R3", "R4"]

checks = []
for reg in PAPER:
    for run in RUNS:
        a, b = REV / "runs" / f"{reg}_{run}" / "members", REV / "runs_fast" / f"{reg}_{run}" / "members"
        same = all(pd.read_parquet(a / f).equals(pd.read_parquet(b / f)) for f in ("tokens.parquet", "events.parquet"))
        ha, hb = np.load(a / "hourly.npz"), np.load(b / "hourly.npz")
        same &= all(np.array_equal(ha[k], hb[k]) for k in ha.files)
        checks.append(dict(region=reg, run=run, members_equal_runs_fast=bool(same)))
    r0 = json.load(open(REV / "runs" / f"{reg}_R0" / "ensemble_metrics.json"))["scores"]
    v5 = json.load(open(ROOT / "projects" / PAPER[reg] / "evaluation" / "ensemble_n100" / "ensemble_metrics.json"))["scores"]
    diff = max(abs(r0[k][q] - v5[k][q]) for k in v5 for q in ("mean", "lo", "hi"))
    checks.append(dict(region=reg, run="R0", R0_scores_equal_v5_paper=bool(diff < 1e-9), max_abs_diff=diff))
print(pd.DataFrame(checks).to_string(index=False))

rows = []
for reg in PAPER:
    for run in RUNS:
        s = json.load(open(REV / "runs" / f"{reg}_{run}" / "ensemble_metrics.json"))["scores"]
        for k, v in s.items():
            rows.append(dict(region=reg, run=run, score=k, mean=v["mean"], lo=v["lo"], hi=v["hi"], n=v["n"]))
long = pd.DataFrame(rows)
r0 = long[long.run == "R0"].set_index(["region", "score"])
long["shift_in_R0_halfwidths"] = [
    (r.mean - r0.loc[(r.region, r.score), "mean"]) / (0.5 * (r0.loc[(r.region, r.score), "hi"] - r0.loc[(r.region, r.score), "lo"]))
    for r in long.itertuples()]
out = REV / "results"
long.to_csv(out / "official_scores_R0_R4.csv", index=False)
long["cell"] = [f"{m:.4g} [{lo:.3g}, {hi:.3g}]" for m, lo, hi in zip(long["mean"], long["lo"], long["hi"])]
wide = long.pivot_table(index=["region", "score"], columns="run", values="cell", aggfunc="first")
wide.to_csv(out / "official_scores_R0_R4_wide.csv")
shift = long.pivot_table(index=["region", "score"], columns="run", values="shift_in_R0_halfwidths")
pd.set_option("display.width", 200)
print(shift.round(2).to_string())
big = long[(long.run != "R0") & (long.shift_in_R0_halfwidths.abs() >= 0.5)]
print("\n|shift| >= 0.5 R0 half widths:")
print(big[["region", "run", "score", "mean", "shift_in_R0_halfwidths"]].round(4).to_string(index=False))
