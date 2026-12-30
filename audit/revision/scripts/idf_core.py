"""The IDF comparison of scripts/diag_idf.py, as a function of saved annual maxima.

Same procedure, seeds and settings as diag_idf.py (pooled GEV per duration on the
annual maxima of all cells and years; observed interval from a 200-replicate
year-block bootstrap, seed = duration; synthetic 24-year records drawn with
replacement from the members, rng 12345, 200 replicates, fits warm-started from
the first 24 members). Validated against projects/<proj>/idf/idf_data.json.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.stats import genextreme

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))
import diag_idf as DI  # noqa: E402
from rainforge_core.evaluation import fit_gev, gev_return_levels  # noqa: E402

DURATIONS, RPS = DI.DURATIONS, DI.RPS


def idf_compare(obs_am: dict, sim_am: dict, n_years: int, boot: int = 200) -> dict:
    """obs_am[d]: pooled (year-major) observed maxima; sim_am[d]: (members, cells)."""
    obs_rl = {d: gev_return_levels(np.asarray(obs_am[d]).ravel(), RPS) for d in DURATIONS}
    obs_ci = {d: DI.year_block_ci(np.asarray(obs_am[d]).ravel(), n_years, RPS, n_boot=boot, seed=d)
              for d in DURATIONS}
    n_mem = sim_am[DURATIONS[0]].shape[0]
    sim24 = {d: {T: [] for T in RPS} for d in DURATIONS}
    rng = np.random.default_rng(12345)
    for d in DURATIONS:
        c0, loc0, sc0 = fit_gev(sim_am[d][:n_years].ravel())
        for _ in range(boot):
            s = sim_am[d][rng.integers(0, n_mem, n_years)].ravel()
            try:
                c, loc, sc = fit_gev(s, start=(c0, loc0, sc0))
            except Exception:
                continue
            if not np.isfinite([c, loc, sc]).all() or sc <= 0:
                continue
            for T in RPS:
                sim24[d][T].append(float(genextreme.ppf(1.0 - 1.0 / T, c, loc=loc, scale=sc)))

    def band(vals):
        v = np.array([x for x in vals if np.isfinite(x)])
        return (float(np.mean(v)), float(np.percentile(v, 5)), float(np.percentile(v, 95))) if v.size else (np.nan,) * 3

    cells = []
    for d in DURATIONS:
        for T in RPS:
            o = obs_rl[d][T]
            m24, lo24, hi24 = band(sim24[d][T])
            olo, ohi = obs_ci[d][T]
            cells.append(dict(duration_h=d, T_yr=T, obs=o, obs_ci_lo=olo, obs_ci_hi=ohi, sim24_mean=m24,
                              sim24_lo=lo24, sim24_hi=hi24, obs_in_sim24=bool(lo24 <= o <= hi24),
                              signed_err_pct=(m24 - o) / o * 100, intervals_overlap=bool(lo24 <= ohi and olo <= hi24)))
    errs = np.array([c["signed_err_pct"] for c in cells])
    return {"cells": cells, "in_band_frac_24yr": float(np.mean([c["obs_in_sim24"] for c in cells])),
            "median_abs_err_pct_24yr": float(np.median(np.abs(errs))),
            "median_signed_err_pct_24yr": float(np.median(errs)), "n_members": int(n_mem)}
