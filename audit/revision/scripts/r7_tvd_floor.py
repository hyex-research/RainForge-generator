"""Sampling-noise floor of the timing TVDs (observations only; written before the R7 preregistration).
For each region: draw n_obs items from the observed distribution (multinomial, 2000 times) and compute the
TVD to the observed distribution. This approximates the TVD a perfect model would show against an observed
sample of this size. Joint: 24x24 (1 h) and 8x8 (3-h blocks)."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(Path(__file__).parent))
import ensemble_eval as EE
PROJ = {"amazon": "amazon_gap12", "saudi": "saudi_v3", "europe": "europe_v3"}
rng = np.random.default_rng(20261214); rows = []
for region, proj in PROJ.items():
    cat = EE._find_typed_catalog(ROOT / "projects" / proj).sort_values("start_time").reset_index(drop=True)
    s = pd.to_datetime(cat.start_time); e = pd.to_datetime(cat.end_time) + pd.Timedelta(hours=1)
    sh, eh = s.dt.hour.values, e.dt.hour.values
    g = ((s.values[1:] - e.values[:-1]) / np.timedelta64(1, "h")).astype(int)
    dists = {"start_hour": np.bincount(sh, minlength=24), "end_hour": np.bincount(eh, minlength=24),
             "gap_residue": np.bincount(g % 24, minlength=24)}
    j = np.zeros((24, 24)); np.add.at(j, (eh[:-1], sh[1:]), 1); dists["joint_1h"] = j.ravel()
    j3 = np.zeros((8, 8)); np.add.at(j3, (eh[:-1] // 3, sh[1:] // 3), 1); dists["joint_3h"] = j3.ravel()
    for k, c in dists.items():
        p = c / c.sum(); n = int(c.sum())
        t = [0.5 * np.abs(rng.multinomial(n, p) / n - p).sum() for _ in range(2000)]
        rows.append(dict(region=region, stat=k, n_obs=n, cells=len(p), floor_median=np.median(t), floor_p95=np.percentile(t, 95)))
df = pd.DataFrame(rows); print(df.round(4).to_string(index=False))
df.to_csv(ROOT / "audit/revision/r7_design/tvd_noise_floor.csv", index=False)
