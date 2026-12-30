#!/usr/bin/env python
"""Recompute, from the raw records and the adopted catalogs, the data facts the paper quotes
(Table 1, Sect. 2.2.1/2.2.2, Supp. S5). Writes projects/audit_data_facts.json."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd, xarray as xr
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "scripts"))
import ensemble_eval as E, paper_regions as PR
out = {}
for r in PR.REGIONS:
    da = xr.open_dataset(ROOT / f"data/processed/{r}_hourly.nc")["precipitation"]
    v = da.values
    yrs = pd.to_datetime(da.time.values).year
    nyr = len(np.unique(yrs))
    fin = np.isfinite(v)
    annual = float(np.nansum(v) / fin.reshape(len(v), -1).all(axis=1).sum() * 8766 / v[0].size) if False else float(np.nanmean(v) * 8766)
    wet = v > 0.1
    cat = E._find_typed_catalog(PR.project_dir(r))
    gaps = (pd.to_datetime(cat.start_time).values[1:] - pd.to_datetime(cat.end_time).values[:-1]) / np.timedelta64(1, "h")
    pj = json.loads((PR.project_dir(r) / "project.json").read_text())
    out[r] = {"annual_mm": annual, "wet_cell_hour_frac_pct": 100 * float(wet.sum() / fin.sum()),
              "mean_wet_intensity": float(v[wet].mean()), "n_years": int(nyr), "n_hours": int(len(v)),
              "grid": list(v.shape[1:]), "n_events_catalog": int(len(cat)), "n_events_project_json": pj["n_events"],
              "longest_gap_h": float(gaps.max()), "missing_hours_all_nan": int((~fin).reshape(len(v), -1).all(axis=1).sum())}
(ROOT / "projects/audit_data_facts.json").write_text(json.dumps(out, indent=1))
for r, d in out.items(): print(r, {k: (round(x, 2) if isinstance(x, float) else x) for k, x in d.items()})
