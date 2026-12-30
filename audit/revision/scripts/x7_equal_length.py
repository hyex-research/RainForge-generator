"""X7 post: in-sample coverage of multi-year means under two interval definitions,
for every in-sample run with saved members.

Statistics: monthly climatology (12 months), diurnal occurrence (24 hours) and
wet fraction, i.e. multi-year means of the 24-year observed record. They are
compared with
  - the 5-95 % range of the 100 single-year members (`sim_band` of the stored
    scores, as in v5), and
  - the 5-95 % range of 2000 synthetic 24-year records, each the mean of 24
    members drawn with replacement (equal-length interval; the construction of
    the 24-year IDF records in idf_core.py and of x7_cv_bands.py, seed 12345
    per run).
The interval computation is x7_cv_bands.bands (unchanged). The stored
single-year band must be reproduced (check column).

Runs: official R3 and R4 (audit/revision/runs/<region>_R3|R4) and every X7
in-sample run in audit/revision/runs_x7 (Naive, ablations, sensitivity,
domains, upper-tail modes and variants, X8, native); CV runs are in
x7_cv_bands.py. Domain runs are compared with their own observed record.

Outputs: audit/revision/results_x7/equal_length_insample.csv (per element) and
equal_length_insample_summary.csv (per run).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import x7_cv_bands as CB  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "audit/revision/results_x7"
REGIONS = ("amazon", "saudi", "europe")


def run_dirs() -> list[tuple[str, str, Path]]:
    out = []
    for r in REGIONS:
        for run in ("R3", "R4"):
            out.append((r, run, ROOT / f"audit/revision/runs/{r}_{run}"))
        for d in sorted((ROOT / "audit/revision/runs_x7").glob(f"{r}_*")):
            run = d.name[len(r) + 1:]
            if "cv" in run.split("_")[0] or run.startswith("arf") or "attempt" in run:
                continue
            if (d / "members/member_stats.json").exists() and (d / "ensemble_metrics.json").exists():
                out.append((r, run, d))
    return out


def main() -> None:
    rows = []
    for region, run, d in run_dirs():
        met = json.loads((d / "ensemble_metrics.json").read_text())
        n_years = int(met["distribution"]["wet_fraction"]["obs_year_band"]["n"])
        for row in CB.bands(d, n_years):
            rows.append(dict(region=region, run=run, n_years=n_years, **row))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "equal_length_insample.csv", index=False)
    print("stored single-year bands reproduced:", bool(df.stored_band_reproduced.all()))
    s = (df.groupby(["region", "run", "stat"])
         .agg(n=("in_member", "size"), in_member=("in_member", "sum"), in_eq=("in_eq", "sum"))
         .reset_index())
    w = s.pivot_table(index=["region", "run"], columns="stat", values=["in_member", "in_eq"])
    w.columns = [f"{st}_{kind}" for kind, st in w.columns]
    w = w.reset_index()
    cols = ["region", "run"] + [f"{st}_{k}" for st in ("monthly", "diurnal", "wet_fraction")
                                for k in ("in_member", "in_eq")]
    w = w[cols].astype({c: int for c in cols[2:]})
    w.to_csv(OUT / "equal_length_insample_summary.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_rows", 200):
        print(w.to_string(index=False))


if __name__ == "__main__":
    main()
