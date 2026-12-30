"""Permutation test: is the observed gap residue (next start hour - first dry hour, mod 24)
dependent on the previous end hour? Statistic: TVD between the observed residue distribution
and the independence convolution; null: shuffle next start hours across pairs (same month)."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))
import ensemble_eval as EE
PROJ = {"amazon": "amazon_gap12", "saudi": "saudi_v3", "europe": "europe_v3"}
rng = np.random.default_rng(20261214)
rows = []
for region, proj in PROJ.items():
    cat = EE._find_typed_catalog(ROOT / "projects" / proj).sort_values("start_time").reset_index(drop=True)
    s = pd.to_datetime(cat["start_time"]); e = pd.to_datetime(cat["end_time"]) + pd.Timedelta(hours=1)
    eh = e.dt.hour.values[:-1]; sh = s.dt.hour.values[1:]; mo = e.dt.month.values[:-1]
    def stat(sh_):
        r = (sh_ - eh) % 24
        p = np.bincount(r, minlength=24) / len(r)
        pe = np.bincount(eh, minlength=24) / len(eh); ps = np.bincount(sh_, minlength=24) / len(sh_)
        pi = np.array([sum(pe[a] * ps[(a + k) % 24] for a in range(24)) for k in range(24)])
        return 0.5 * np.abs(p - pi).sum()
    t0 = stat(sh)
    null = []
    for _ in range(2000):
        sh_p = sh.copy()
        for m in range(1, 13):
            i = np.flatnonzero(mo == m); sh_p[i] = sh[rng.permutation(i)]
        null.append(stat(sh_p))
    null = np.array(null)
    rows.append(dict(region=region, n_pairs=len(sh), TVD_obs=t0, null_median=np.median(null),
                     null_p95=np.percentile(null, 95), p_value=(1 + (null >= t0).sum()) / (1 + len(null))))
df = pd.DataFrame(rows); print(df.round(4).to_string(index=False))
df.to_csv(ROOT / "audit/revision/results_x1/phase_residue_perm.csv", index=False)
