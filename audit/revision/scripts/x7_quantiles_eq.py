"""X7 post: 24-year equal-length intervals for the wet-hour intensity quantiles
(v6 Supplement Fig. S2 d-f), default model R3.

Input: field_capture.py --mode quantiles for the 100 R3 members of each region
(regenerated with the v1.0 code; each member's domain-mean hourly series was
checked bitwise against audit/revision/runs/<region>_R3). For every member:
the exact wet-hour quantiles (np.percentile of all cell-hours > 0.1 mm/h, the
definition of evaluation.fields.intensity_quantiles) and a histogram of the
wet-hour intensities on log bins of relative width 1e-4.

Equal-length interval: 2000 synthetic 24-year records, each 24 members drawn
with replacement (rng seed 12345, as x7_cv_bands.bands); the quantiles of a
record are computed from its POOLED wet-hour sample (sum of the member
histograms), not by averaging annual quantiles. The pooled-histogram quantile
interpolates linearly within a bin, at the rank np.percentile uses.

Checks
  a. the exact per-member quantiles reproduce the stored single-year band
     (ensemble_metrics.json extremes.intensity_quantiles.sim_band mean/lo/hi);
  b. per member, histogram quantile vs exact quantile (max relative error);
  c. for 3 records per region, pooled-histogram quantile vs np.percentile of
     the concatenated sorted member values (kept by field_capture.py).

Output: audit/revision/results_x7/intensity_quantiles_eq.csv and _checks.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
# directory of the field_capture.py --mode quantiles outputs (R3_<region>.npz, values_<region>/)
CAP = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "output/quantiles"
OUT = ROOT / "audit/revision/results_x7"
REGIONS = ("amazon", "saudi", "europe")
N_BOOT, N_YEARS, SEED = 2000, 24, 12345


def edges(n_bins: int, step: float, thr: float) -> np.ndarray:
    return thr * np.exp(step * np.arange(n_bins + 1))


def hist_quantiles(h: np.ndarray, e: np.ndarray, qs) -> list[float]:
    """Quantiles of a binned sample at np.percentile's (linear) rank."""
    c = np.cumsum(h, dtype=np.int64); n = int(c[-1])
    out = []
    for q in qs:
        pos = (n - 1) * q / 100.0
        vals = []
        for r in (int(np.floor(pos)), min(int(np.floor(pos)) + 1, n - 1)):   # 0-based order statistics
            b = int(np.searchsorted(c, r + 1))                                # bin holding order stat r
            before = c[b - 1] if b > 0 else 0
            frac = (r - before + 0.5) / h[b]
            vals.append(e[b] + frac * (e[b + 1] - e[b]))
        out.append(vals[0] + (pos - np.floor(pos)) * (vals[1] - vals[0]))
    return out


def main() -> None:
    rows, checks = [], {}
    for r in REGIONS:
        z = np.load(CAP / f"R3_{r}.npz")
        seeds, exact, H = z["seeds"], z["exact_q"], z["hist"].astype(np.int64)
        qs = list(z["quantiles"]); step = float(z["log_step"]); thr = float(z["threshold"])
        order = np.argsort(seeds); seeds, exact, H = seeds[order], exact[order], H[order]
        e = edges(H.shape[1], step, thr)
        met = json.loads((ROOT / f"audit/revision/runs/{r}_R3/ensemble_metrics.json").read_text())
        iq = met["extremes"]["intensity_quantiles"]
        lo1, hi1 = np.percentile(exact, [5, 95], axis=0)
        mean1 = exact.mean(axis=0)
        a_ok = bool(np.allclose(np.round(mean1, 6), iq["sim_band"]["mean"], atol=1e-4)
                    and np.allclose(lo1, iq["sim_band"]["lo"], atol=1e-4) and np.allclose(hi1, iq["sim_band"]["hi"], atol=1e-4))
        hq = np.array([hist_quantiles(H[i], e, qs) for i in range(len(seeds))])
        b_err = float(np.max(np.abs(hq / exact - 1)))
        rng = np.random.default_rng(SEED)
        idx = rng.integers(0, len(seeds), size=(N_BOOT, N_YEARS))
        rec = np.array([hist_quantiles(H[ix].sum(axis=0), e, qs) for ix in idx])
        loN, hiN = np.percentile(rec, [5, 95], axis=0)
        # check c: exact pooled quantiles for 3 records
        vdir = CAP / f"values_{r}"
        c_err = []
        for k in range(3):
            v = np.concatenate([np.load(vdir / f"member{int(seeds[j]):03d}.npy") for j in idx[k]])
            ex = [float(np.percentile(v, q)) for q in qs]
            c_err.append(float(np.max(np.abs(np.array(rec[k]) / np.array(ex) - 1))))
        checks[r] = {"members": int(len(seeds)), "dm_matches_R3_archive": f"{int(z['dm_matches_reference'].sum())}/{len(z['dm_matches_reference'])}",
                     "a_single_year_band_reproduced": a_ok, "b_max_rel_err_hist_vs_exact_member": b_err,
                     "c_max_rel_err_pooled_hist_vs_exact": max(c_err)}
        for j, q in enumerate(qs):
            o = float(iq["obs"][j])
            rows.append(dict(region=r, quantile=q, obs=o, sim_member_mean=float(mean1[j]),
                             member_lo=float(lo1[j]), member_hi=float(hi1[j]),
                             eq_mean=float(rec[:, j].mean()), eq_lo=float(loN[j]), eq_hi=float(hiN[j]),
                             in_member=bool(lo1[j] <= o <= hi1[j]), in_eq=bool(loN[j] <= o <= hiN[j])))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "intensity_quantiles_eq.csv", index=False)
    (OUT / "intensity_quantiles_eq_checks.json").write_text(json.dumps(checks, indent=2) + "\n")
    print(json.dumps(checks, indent=2))
    with pd.option_context("display.width", 200):
        print(df.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
