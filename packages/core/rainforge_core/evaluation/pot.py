"""Peaks-over-threshold (generalized Pareto) tail of the per-event areal peak.

One implementation shared by the experiment script, the shipped pipeline and
the design-storm synthesis, so that every return level quoted anywhere comes
from the same fit on the same per-event peaks.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import genpareto

from ..events.features import PEAK_WINDOW_HOURS, rolling_sum


def per_event_peaks(domain_mean: np.ndarray, times: np.ndarray, catalog: pd.DataFrame,
                    window_hours: int = PEAK_WINDOW_HOURS) -> np.ndarray:
    """Peak ``window_hours`` accumulation of the domain-mean series inside each event.

    ``domain_mean`` is the hourly domain-mean series of the record (missing
    hours already set to zero) on the time axis ``times``; the event bounds
    come from the catalog's start/end columns (inclusive).
    """
    s = pd.to_datetime(catalog["start_time"]).to_numpy()
    e = pd.to_datetime(catalog["end_time"]).to_numpy()
    out = np.empty(len(catalog))
    for i, (a, b) in enumerate(zip(s, e)):
        mv = domain_mean[int(np.searchsorted(times, a, "left")):
                         int(np.searchsorted(times, b, "right"))]
        out[i] = rolling_sum(mv, window_hours).max() if mv.size else 0.0
    return out


def fit_pot(peaks: np.ndarray, q: float, n_years: float):
    """GPD fit to the excesses over the ``q`` quantile of *peaks*.

    Returns ``(u, xi, sigma, lambda_per_year)`` or ``None`` when fewer than 10
    exceedances exist or the fit is degenerate.
    """
    peaks = np.asarray(peaks, dtype=float)
    u = float(np.quantile(peaks, q))
    exc = peaks[peaks > u] - u
    if exc.size < 10:
        return None
    try:
        xi, _, sigma = genpareto.fit(exc, floc=0.0)
    except Exception:
        return None
    if not np.isfinite([xi, sigma]).all() or sigma <= 0:
        return None
    return u, float(xi), float(sigma), exc.size / n_years


def rl_from_pot(u: float, xi: float, sigma: float, lam_yr: float, T: float) -> float:
    """Return level of period ``T`` years: ``u + GPD^-1(1 - 1/(lambda T))``."""
    return float(u + genpareto.ppf(1.0 - 1.0 / (lam_yr * T), xi, scale=sigma))


def bootstrap_ci(peaks, event_years, q, rps, n_boot=600, seed=0) -> dict[int, list[float]]:
    """Block bootstrap by calendar year: resample years with replacement, refit the
    POT and recompute RL(T). Propagates threshold, rate and shape uncertainty.
    Returns ``{T: [p5, p95]}`` (NaN when fewer than 50 refits succeeded)."""
    peaks = np.asarray(peaks, dtype=float)
    event_years = np.asarray(event_years)
    rng = np.random.default_rng(seed)
    years = np.unique(event_years)
    ny = len(years)
    samples = {int(T): [] for T in rps}
    for _ in range(n_boot):
        pick = rng.choice(years, size=ny, replace=True)
        pooled = np.concatenate([peaks[event_years == y] for y in pick])
        fit = fit_pot(pooled, q, ny)
        if fit is None:
            continue
        u, xi, sigma, lam = fit
        for T in rps:
            v = rl_from_pot(u, xi, sigma, lam, T)
            if np.isfinite(v):
                samples[int(T)].append(v)
    ci = {}
    for T in rps:
        a = np.asarray(samples[int(T)], float)
        ci[int(T)] = ([float(np.percentile(a, 5)), float(np.percentile(a, 95))]
                      if a.size >= 50 else [float("nan"), float("nan")])
    return ci


def threshold_sweep(peaks, n_years, qs=(0.90, 0.925, 0.95, 0.975)) -> list[dict]:
    """Shape and 1000-year level across candidate threshold quantiles."""
    rows = []
    for q in qs:
        fit = fit_pot(peaks, q, n_years)
        if fit is None:
            continue
        u, xi, sigma, lam = fit
        rows.append({"q": q, "u": u, "xi": xi, "sigma": sigma,
                     "n_exceed": int(round(lam * n_years)),
                     "rl1000": rl_from_pot(u, xi, sigma, lam, 1000)})
    return rows
