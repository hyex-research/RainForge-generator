#!/usr/bin/env python
"""X6 sensitivity re-evaluated with the formal configuration's synthetic ensemble (R3).

Observed side: Saudi IMERG record, original (main analysis, author decision A) and QC
(same rule as x6_sensitivity.py: value >= 50 mm/h and at most 2 cells of the 5x5 window above
0.1 mm/h -> 0). Synthetic side: R3 annual maxima, runs_x1/saudi_R3/members/annual_maxima.npz
(bit-identical to the official R3 members). IDF procedure: idf_core (diag_idf.py).
Design templates do not depend on the sampler; their QC results in x6/sens_design_templates.csv stand.
Output: audit/revision/x6/sens_idf_cells_R3.csv, sens_idf_summary_R3.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import ensemble_eval as ee  # noqa: E402
import idf_core  # noqa: E402
from rainforge_core.evaluation import annual_maxima  # noqa: E402

OUT = ROOT / "audit/revision/x6"
HI, WIN, MAXWET = 50.0, 2, 2


def qc_flags(vals: np.ndarray) -> np.ndarray:
    v = np.nan_to_num(vals, nan=0.0)
    flags = np.zeros(v.shape, dtype=bool)
    for t, y, x in zip(*np.nonzero(v >= HI)):
        w = v[t, max(y - WIN, 0):y + WIN + 1, max(x - WIN, 0):x + WIN + 1]
        if int((w > 0.1).sum()) <= MAXWET:
            flags[t, y, x] = True
    return flags


obs = ee._load_obs(ROOT / "projects/saudi_v3").load()
f = qc_flags(obs.values)
assert int(f.sum()) == 6, int(f.sum())
qc = obs.copy(data=np.where(f, 0.0, obs.values).astype(obs.dtype))
n_years = len(np.unique(pd.to_datetime(obs.time.values).year))
z = np.load(ROOT / "audit/revision/runs_x1/saudi_R3/members/annual_maxima.npz")
sim_am = {d: z[f"sim_{d}"].astype(float) for d in idf_core.DURATIONS}
rows, summ = [], []
for lab, da in (("original", obs), ("qc", qc)):
    am = annual_maxima(da, idf_core.DURATIONS, areal=False)
    r = idf_core.idf_compare(am, sim_am, n_years)
    e = np.array([c["signed_err_pct"] for c in r["cells"]])
    summ.append(dict(synthetic="R3", obs_version=lab, median_signed_pct=float(np.median(e)),
                     median_abs_pct=float(np.median(np.abs(e))), max_abs_pct=float(np.abs(e).max()),
                     n_positive=int((e > 0).sum()), in_band=int(sum(c["obs_in_sim24"] for c in r["cells"])), n_cells=len(e)))
    rows += [dict(synthetic="R3", obs_version=lab, **c) for c in r["cells"]]
pd.DataFrame(rows).to_csv(OUT / "sens_idf_cells_R3.csv", index=False)
s = pd.DataFrame(summ); s.to_csv(OUT / "sens_idf_summary_R3.csv", index=False)
print(s.round(3).to_string(index=False))
