#!/usr/bin/env python
"""Gumbel against GEV for the design-rainfall application (Supplement S4.3).

The design depth gives one value per year, so the observed sample has 24
points. The paper fits a Gumbel to it. This script repeats the analysis with a
GEV, whose shape parameter is free, to show what the choice costs and what it
buys. The GEV is fitted two ways, because maximum likelihood is known to be
erratic in samples this small and the L-moment estimator (Hosking et al., 1985)
is the usual remedy:

  gumbel   two parameters, maximum likelihood (the paper's choice)
  gev_ml   three parameters, maximum likelihood
  gev_lm   three parameters, L-moments

It reads the annual maxima saved by app_designstorm_regions.py, so nothing is
regenerated. Intervals are 95% bootstrap over years with the seeds and the
number of replicates of app_designstorm_regions.py, so the Gumbel rows repeat
the numbers in the paper exactly and every fit sees the same resamples.

Usage:  python scripts/diag_design_gev.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.special import gamma
from scipy.stats import genextreme, gumbel_r

from rainforge_core.evaluation import fit_gev

ROOT = Path(__file__).resolve().parents[1]
REGIONS = {"Amazon": "amazon_gap12", "Saudi Arabia": "saudi_v3", "Europe": "europe_v3"}
RPS = (2, 5, 10, 25, 50, 100)
N_BOOT = 500


def _q(T):
    return 1.0 - 1.0 / np.asarray(T, float)


def fit_gumbel(m):
    loc, sc = gumbel_r.fit(m)
    return 0.0, gumbel_r.ppf(_q(RPS), loc=loc, scale=sc)


def fit_gev_ml(m):
    c, loc, sc = fit_gev(m)              # refitted until the likelihood stops improving
    return -c, genextreme.ppf(_q(RPS), c, loc=loc, scale=sc)


def fit_gev_lm(m):
    """GEV by L-moments. Returns the shape in the xi convention (xi > 0 heavy)."""
    x = np.sort(np.asarray(m, float)); n = x.size
    j = np.arange(1, n + 1)
    b0 = x.mean()
    b1 = np.sum((j - 1) / (n - 1) * x) / n
    b2 = np.sum((j - 1) * (j - 2) / ((n - 1) * (n - 2)) * x) / n
    l1, l2, l3 = b0, 2 * b1 - b0, 6 * b2 - 6 * b1 + b0
    c = 2.0 / (3.0 + l3 / l2) - np.log(2) / np.log(3)
    k = 7.8590 * c + 2.9554 * c * c                     # Hosking's k = -xi
    if abs(k) < 1e-6:
        k = 1e-6
    sc = l2 * k / ((1 - 2.0 ** (-k)) * gamma(1 + k))
    loc = l1 - sc * (1 - gamma(1 + k)) / k
    return -k, genextreme.ppf(_q(RPS), k, loc=loc, scale=sc)


FITS = {"gumbel": fit_gumbel, "gev_ml": fit_gev_ml, "gev_lm": fit_gev_lm}


def analyse(m, seed):
    m = np.asarray(m, float)
    out = {}
    for name, fit in FITS.items():
        xi, rl = fit(m)
        rng = np.random.default_rng(seed)
        bx, br = [], []
        for _ in range(N_BOOT):
            try:
                x, r = fit(rng.choice(m, size=m.size, replace=True))
            except Exception:
                continue
            if np.isfinite(r).all():
                bx.append(x); br.append(r)
        br = np.asarray(br)
        lo, hi = np.percentile(br, 2.5, axis=0), np.percentile(br, 97.5, axis=0)
        out[name] = {"shape_xi": float(xi),
                     "shape_xi_ci": [float(np.percentile(bx, 2.5)), float(np.percentile(bx, 97.5))],
                     "levels": {str(T): [float(rl[k]), float(lo[k]), float(hi[k])]
                                for k, T in enumerate(RPS)}}
    return out


def main() -> None:
    for region, proj in REGIONS.items():
        d = ROOT / "projects" / proj / "designstorm"
        src = json.loads((d / "design_pointwise.json").read_text())
        res = {"n_obs": len(src["obs_am"]), "n_sim": len(src["sim_am"]), "n_boot": N_BOOT,
               "obs": analyse(src["obs_am"], 1), "sim": analyse(src["sim_am"], 2)}
        check = [str(T) for T in RPS if T <= res["n_obs"]]
        for name in FITS:
            o, s = res["obs"][name]["levels"], res["sim"][name]["levels"]
            res[f"agree_pct_median_{name}"] = float(np.median(
                [abs(s[t][0] - o[t][0]) / o[t][0] * 100 for t in check]))
            res[f"ci_shrink_median_{name}"] = float(np.median(
                [(o[t][2] - o[t][1]) / (s[t][2] - s[t][1]) for t in map(str, RPS)]))
            res[f"obs_rel_ci_width_100yr_{name}"] = float((o["100"][2] - o["100"][1]) / o["100"][0])
        # how far the two GEV central estimates sit from the Gumbel one, observed record
        g = res["obs"]["gumbel"]["levels"]
        for name in ("gev_ml", "gev_lm"):
            v = res["obs"][name]["levels"]
            res[f"obs_maxdiff_vs_gumbel_pct_{name}"] = float(max(
                abs(v[t][0] - g[t][0]) / g[t][0] * 100 for t in check))
        (d / "design_gev_sensitivity.json").write_text(json.dumps(res, indent=2))

        print(f"\n=== {region}  (obs n={res['n_obs']}, synthetic n={res['n_sim']}) ===")
        for who in ("obs", "sim"):
            for name in FITS:
                r = res[who][name]; L = r["levels"]
                print(f"  {who:3s} {name:7s} xi={r['shape_xi']:+.2f} "
                      f"[{r['shape_xi_ci'][0]:+.2f},{r['shape_xi_ci'][1]:+.2f}]   "
                      + "  ".join(f"T{t}: {L[t][0]:.1f} [{L[t][1]:.1f},{L[t][2]:.1f}]"
                                  for t in ("10", "25", "100")))
        for name in FITS:
            print(f"  {name:7s} agreement {res[f'agree_pct_median_{name}']:.1f}%   "
                  f"interval ratio {res[f'ci_shrink_median_{name}']:.2f}   "
                  f"obs 100-yr interval / estimate {res[f'obs_rel_ci_width_100yr_{name}']:.2f}")


if __name__ == "__main__":
    main()
