#!/usr/bin/env python
"""v1.0 freeze gate: members generated with the frozen defaults must equal earlier members bit for bit.

  freeze_gate/<r>_R0 (--legacy-sequencing)  vs runs_x1/<r>_R0  (v5; R0 = paper, round 2-3)
  freeze_gate/<r>_R3 (no sequencing flags)  vs runs/<r>_R3     (official R3, full metrics)  and runs_x1/<r>_R3
  freeze_gate/<r>_R4 (--type-sampling month_marginal) vs runs/<r>_R4 (official R4, full metrics)
Compared: token table (same columns, every value), re-extracted events, hourly domain means and
wet-cell counts, and where both sides have them, cell annual maxima and cell dry-spell histograms.
Output: audit/revision/freeze_gate/gate_result.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
REV = ROOT / "audit/revision"
PAIRS = {"R0": ["runs_x1"], "R3": ["runs", "runs_x1"], "R4": ["runs"]}
rows = []
for region in ("amazon", "saudi", "europe"):
    for run, refs in PAIRS.items():
        a = REV / "freeze_gate" / f"{region}_{run}" / "members"
        for ref in refs:
            b = REV / ref / f"{region}_{run}" / "members"
            ta, tb = pd.read_parquet(a / "tokens.parquet"), pd.read_parquet(b / "tokens.parquet")
            r = dict(region=region, run=run, reference=ref, tokens_same_columns=list(ta.columns) == list(tb.columns),
                     tokens_equal=ta.equals(tb),
                     events_equal=pd.read_parquet(a / "events.parquet").equals(pd.read_parquet(b / "events.parquet")))
            ha, hb = np.load(a / "hourly.npz"), np.load(b / "hourly.npz")
            r["hourly_equal"] = all(np.array_equal(ha[k], hb[k]) for k in hb.files)
            for f in ("annual_maxima.npz", "cell_dry_spells.npz"):
                if (b / f).exists():
                    za, zb = np.load(a / f), np.load(b / f)
                    r[f.split(".")[0] + "_equal"] = all(np.array_equal(za[k], zb[k]) for k in zb.files)
            r["members"] = int(ta.member.nunique())
            rows.append(r)
df = pd.DataFrame(rows)
df.to_csv(REV / "freeze_gate/gate_result.csv", index=False)
print(df.to_string(index=False))
flags = df.drop(columns=["region", "run", "reference", "members"]).fillna(True).astype(bool)
print("GATE PASSED" if flags.all().all() else "GATE FAILED")
