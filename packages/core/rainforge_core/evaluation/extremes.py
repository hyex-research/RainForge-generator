"""Extreme-value / intensity-duration-frequency (IDF) analysis.

Annual maxima of D-hour accumulated precipitation and Generalized Extreme Value
(GEV) return levels — the standard engineering description of rainfall extremes.
These statistics are *not* directly fitted by the generator, so reproducing them
is an emergent validation of the synthetic extremes.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import xarray as xr
from scipy.stats import genextreme, gumbel_r


def _rolling_window_max(vals: np.ndarray, d: int) -> np.ndarray:
    """Max of the D-step rolling sum along axis 0. ``vals`` is (T, ...)."""
    if d <= 1:
        return vals.max(axis=0)
    cs = np.concatenate([np.zeros((1,) + vals.shape[1:]), np.cumsum(vals, axis=0)], axis=0)
    roll = cs[d:] - cs[:-d]                       # sum over each length-d window
    return roll.max(axis=0)


def annual_maxima(
    da: xr.DataArray,
    durations=(1, 3, 6, 12, 24, 48),
    areal: bool = False,
) -> dict[int, np.ndarray]:
    """Per-(year[, cell]) annual maxima of D-hour accumulation.

    Parameters
    ----------
    da : (time, y, x) precipitation. NaNs (missing hours) are treated as 0.
    durations : accumulation windows in hours.
    areal : if True use the domain-mean series (one value per year); else pool
        per-cell maxima (n_years * n_cells values per duration).

    Returns
    -------
    dict[duration] -> 1-D array of annual maxima.
    """
    times = pd.to_datetime(da["time"].values)
    years = times.year.to_numpy()
    vals = np.nan_to_num(da.values, nan=0.0)      # (T, Y, X)
    if areal:
        vals = vals.mean(axis=(1, 2))[:, None, None]
    out: dict[int, list] = {int(d): [] for d in durations}
    for y in np.unique(years):
        vy = vals[years == y]
        if vy.shape[0] < max(durations):
            continue                              # skip incomplete years
        for d in durations:
            out[int(d)].append(_rolling_window_max(vy, int(d)))
    return {d: np.asarray(v).ravel() for d, v in out.items()}


def fit_gev(sample, start=None, max_refits=10, rtol=1e-7):
    """Maximum-likelihood GEV fit, refitted until the likelihood stops improving.

    ``scipy.stats.genextreme.fit`` runs a Nelder-Mead search that can stop well
    short of the optimum on large samples: on annual maxima pooled over 8100
    cells and 24 years it returned return levels up to 60 % off, outside the
    year-block bootstrap interval of the same sample. Each refit starts from the
    previous solution; the loop ends when the log-likelihood gains less than
    ``rtol`` of its magnitude. ``start`` = (shape, loc, scale) warm-starts the
    first fit (e.g. a bootstrap replicate started from the full-sample fit).

    Returns (shape, loc, scale) in scipy's convention.
    """
    x = np.asarray(sample, dtype=float)
    x = x[np.isfinite(x)]
    p = genextreme.fit(x) if start is None else genextreme.fit(
        x, start[0], loc=start[1], scale=start[2])
    ll = genextreme.logpdf(x, *p).sum()
    for _ in range(max_refits):
        q = genextreme.fit(x, p[0], loc=p[1], scale=p[2])
        llq = genextreme.logpdf(x, *q).sum()
        if not np.isfinite(llq) or llq <= ll:
            break
        gain, p, ll = llq - ll, q, llq
        if gain <= rtol * max(1.0, abs(ll)):
            break
    return tuple(float(v) for v in p)


def gev_return_levels(maxima, return_periods=(2, 5, 10, 25, 50, 100)) -> dict:
    """Fit a GEV to annual maxima and return the level for each return period.

    Returns ``{"params": (shape, loc, scale), T: level, ...}``. Falls back to
    empirical (plotting-position) quantiles if the GEV fit is degenerate.
    """
    m = np.asarray(maxima, dtype=float)
    m = m[np.isfinite(m)]
    if len(m) < 5 or np.allclose(m, m[0]):
        return {"params": None, **{int(T): float("nan") for T in return_periods}}
    try:
        c, loc, scale = fit_gev(m)
        if not np.isfinite([c, loc, scale]).all() or scale <= 0:
            raise ValueError
        out = {"params": (float(c), float(loc), float(scale))}
        for T in return_periods:
            out[int(T)] = float(genextreme.ppf(1.0 - 1.0 / T, c, loc=loc, scale=scale))
        return out
    except Exception:
        out = {"params": None}
        for T in return_periods:
            q = 1.0 - 1.0 / T
            out[int(T)] = float(np.quantile(m, min(q, 1 - 1e-6)))
        return out


def gumbel_return_levels(maxima, return_periods=(2, 5, 10, 25, 50, 100)) -> dict:
    """Fit a Gumbel (2-parameter EV1) to annual maxima and return levels.

    Preferred for design-rainfall on small samples: no shape parameter to
    blow up, the classic choice for IDF/design-storm analysis.
    """
    m = np.asarray(maxima, dtype=float)
    m = m[np.isfinite(m)]
    if len(m) < 3 or np.allclose(m, m[0]):
        return {"params": None, **{int(T): float("nan") for T in return_periods}}
    loc, scale = gumbel_r.fit(m)
    out = {"params": (float(loc), float(scale))}
    for T in return_periods:
        out[int(T)] = float(gumbel_r.ppf(1.0 - 1.0 / T, loc=loc, scale=scale))
    return out


def empirical_return_levels(maxima, return_periods=(2, 5, 10, 25, 50, 100)) -> dict:
    """Return levels by Weibull plotting position (no distribution assumption)."""
    m = np.sort(np.asarray(maxima, dtype=float))
    m = m[np.isfinite(m)]
    n = len(m)
    if n == 0:
        return {int(T): float("nan") for T in return_periods}
    # exceedance prob p = 1/T -> non-exceedance 1-1/T -> rank r = (1-1/T)(n+1)
    out = {}
    for T in return_periods:
        r = (1.0 - 1.0 / T) * (n + 1)
        idx = min(max(int(np.ceil(r)) - 1, 0), n - 1)
        out[int(T)] = float(m[idx])
    return out
