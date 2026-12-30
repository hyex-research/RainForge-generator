#!/usr/bin/env python
"""Source diversity under two definitions, and how often the strongest catalogue events are used.

Diversity (all tokens, instantiated source = inst_source_event_id):
  inverse Simpson  1 / sum p_i^2        (used by the R7 preregistration, criterion 12)
  exp(Shannon)     exp(-sum p_i ln p_i)  (the definition of the old Supplement figure S4)
The two are different numbers and are reported side by side, never compared with each other.

Strong events are defined on the catalogue itself, not by use: top 1 % and top 10 % of events by
(a) the original peak intensity (peak_intensity, max cell-hour) and (b) the areal event rainfall
(total_volume / 900 cells). For each run: share of tokens drawn from these events (uniform use would
give about 1 % / 10 %), use per strong event relative to use per other event, and the share of the
synthetic rainfall (token areal depth) they supply.
Output: audit/revision/results_r7/r7_source_usage.csv, r7_source_diversity_defs.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))
import ensemble_eval as EE  # noqa: E402

PROJ = {"amazon": "amazon_gap12", "saudi": "saudi_v3", "europe": "europe_v3"}
RUNS = {"R0": "runs_x1", "R3": "runs_x1", "R7": "runs_r7"}
OUT = ROOT / "audit/revision/results_r7"
rows, div = [], []
for region, proj in PROJ.items():
    cat = EE._find_typed_catalog(ROOT / "projects" / proj)
    ids = cat["event_id"].astype(int).to_numpy()
    feats = {"peak": cat["peak_intensity"].to_numpy(float), "areal": (cat["total_volume"] / 900.0).to_numpy(float)}
    for run, base in RUNS.items():
        tok = pd.read_parquet(ROOT / f"audit/revision/{base}/{region}_{run}/members/tokens.parquet")
        src = tok["inst_source_event_id"].astype(int).to_numpy(); rain = tok["areal_depth_mm"].to_numpy(float)
        u, c = np.unique(src, return_counts=True); p = c / c.sum()
        div.append(dict(region=region, run=run, tokens=len(src), distinct=len(u), catalogue=len(ids),
                        inverse_simpson=float(1 / np.sum(p ** 2)), exp_shannon=float(np.exp(-np.sum(p * np.log(p))))))
        for fname, f in feats.items():
            for q in (99, 90):
                thr = np.percentile(f, q)
                strong = set(ids[f > thr])
                is_s = np.isin(src, list(strong))
                n_s = len(strong); n_o = len(ids) - n_s
                rows.append(dict(region=region, run=run, feature=fname, top_pct=100 - q, n_strong_events=n_s,
                                 token_share=float(is_s.mean()),
                                 use_ratio_strong_vs_other=float((is_s.sum() / n_s) / ((~is_s).sum() / n_o)),
                                 rain_share=float(rain[is_s].sum() / rain.sum()),
                                 strong_events_never_used=int(len(strong - set(u)))))
d = pd.DataFrame(div); d.to_csv(OUT / "r7_source_diversity_defs.csv", index=False)
r = pd.DataFrame(rows); r.to_csv(OUT / "r7_source_usage.csv", index=False)
pd.set_option("display.width", 220)
print(d.round(1).to_string(index=False))
print(r.round(4).to_string(index=False))
