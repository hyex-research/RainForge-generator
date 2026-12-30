"""Archived ensemble evaluation, for the regression test of the scoring code.

``inputs()`` builds a fixed observed record, three synthetic members and their event
catalogs (fixed seeds, spatially structured fields with a diurnal cycle).
``archived_eval_b693684.json`` holds ``compute_ensemble_metrics`` on these inputs as
computed at commit b693684, before the observed-side cache, the pre-sorted wet-hour
sample and the scoring scope were added. It was written by running this file with
that commit's package on the path:

    PYTHONPATH=<checkout of b693684>/packages/core python packages/core/tests/fixtures/archived_eval.py

Single-threaded (OMP/BLAS/numba 1 thread).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE / "archived_eval_b693684.json"


def _field(rng, ny, nx):
    """One wet hour: a smooth blob plus noise, in mm/h."""
    yy, xx = np.mgrid[0:ny, 0:nx]
    cy, cx = rng.uniform(0, ny), rng.uniform(0, nx)
    r = rng.uniform(1.5, 4.0)
    blob = np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * r ** 2))
    return (rng.gamma(1.5, 2.0) * blob + rng.uniform(0, 0.3, (ny, nx))).astype("float32")


def _cube(start, n_days, seed, ny=8, nx=9, peak=15):
    rng = np.random.default_rng(seed)
    nt = 24 * n_days
    times = pd.date_range(start, periods=nt, freq="h")
    data = np.zeros((nt, ny, nx), dtype="float32")
    t = 0
    while t < nt:                                    # events of 1-30 h separated by dry gaps
        t += int(rng.integers(3, 60))
        dur = int(rng.integers(1, 31))
        hour = times[min(t, nt - 1)].hour
        if rng.random() < 0.35 + 0.5 * np.exp(-((hour - peak) ** 2) / 18.0):
            for k in range(t, min(t + dur, nt)):
                data[k] = _field(rng, ny, nx)
        t += dur
    return xr.DataArray(data, dims=["time", "y", "x"], name="precip",
                        coords={"time": times, "y": 20.0 + 0.1 * np.arange(ny),
                                "x": 40.0 + 0.1 * np.arange(nx)})


def _catalog(seed, n):
    rng = np.random.default_rng(seed)
    start = pd.Timestamp("2001-01-01") + pd.to_timedelta(np.sort(rng.integers(0, 3 * 365 * 24, n)), unit="h")
    return pd.DataFrame({"start_time": start,
                         "duration_hours": rng.integers(1, 40, n).astype(float),
                         "total_volume": rng.gamma(2.0, 50.0, n)})


def inputs():
    obs = _cube("2001-01-01", 3 * 365, seed=1)
    sims = [_cube("2020-01-01", 120, seed=s, peak=14) for s in (2, 3, 4)]
    obs_cat = _catalog(10, 300)
    sim_cats = [_catalog(11 + i, 35) for i in range(3)]
    return obs, sims, obs_cat, sim_cats


def compute(**kw):
    from rainforge_core.evaluation import compute_ensemble_metrics
    obs, sims, obs_cat, sim_cats = inputs()
    return compute_ensemble_metrics(obs, sims, threshold=0.1, acf_max_lag=24,
                                    obs_catalog=obs_cat, sim_catalogs=sim_cats, **kw)


if __name__ == "__main__":
    rep = compute()
    ARCHIVE.write_text(json.dumps(rep, indent=1, default=str) + "\n")
    print(f"wrote {ARCHIVE} ({ARCHIVE.stat().st_size / 1e3:.0f} kB)")
