"""Quantitative goodness-of-fit / distance metrics for obs vs. sim.

These reduce the visual obs-vs-sim comparison curves to single numbers that
can be tabulated in a paper:

- **KS**  — two-sample Kolmogorov–Smirnov statistic (+ p-value) for comparing
  two empirical *distributions* (e.g. hourly intensities, event durations).
- **Wasserstein** — 1st-order earth-mover distance between two distributions,
  in the physical units of the variable.
- **PBIAS** — percent bias of a scalar / aggregate statistic,
  ``100 * (sim - obs) / obs`` (sign convention: positive = sim too high).
- **RMSE** / **NRMSE** — root-mean-square error between two aligned *curves*
  (e.g. ACF lag profiles, monthly climatology, spatial-correlation curves).
"""

from __future__ import annotations

import numpy as np
from scipy.stats import ks_2samp, wasserstein_distance


def _clean(arr) -> np.ndarray:
    a = np.asarray(arr, dtype=float).ravel()
    return a[np.isfinite(a)]


def distribution_distance(obs_samples, sim_samples) -> dict:
    """Compare two empirical distributions of raw samples.

    Returns a dict with ``ks``, ``ks_pvalue``, ``wasserstein`` and the two
    sample sizes. NaN/Inf are dropped. If either side is empty, distance
    fields are ``None``.
    """
    o = _clean(obs_samples)
    s = _clean(sim_samples)
    if len(o) == 0 or len(s) == 0:
        return {
            "ks": None, "ks_pvalue": None, "wasserstein": None,
            "n_obs": int(len(o)), "n_sim": int(len(s)),
        }
    ks = ks_2samp(o, s)
    return {
        "ks": round(float(ks.statistic), 4),
        "ks_pvalue": round(float(ks.pvalue), 4),
        "wasserstein": round(float(wasserstein_distance(o, s)), 4),
        "n_obs": int(len(o)),
        "n_sim": int(len(s)),
    }


def pbias(obs_value: float, sim_value: float) -> float | None:
    """Percent bias of a scalar statistic: ``100 * (sim - obs) / obs``.

    Returns ``None`` when *obs_value* is zero (undefined).
    """
    if obs_value is None or sim_value is None:
        return None
    denom = float(obs_value)
    if denom == 0:
        return None
    return round(100.0 * (float(sim_value) - denom) / denom, 2)


def curve_rmse(obs_curve, sim_curve) -> dict:
    """RMSE and normalized RMSE between two aligned 1-D curves.

    Positions where either curve is NaN/None are ignored. NRMSE is normalized
    by the observed range (max-min); ``None`` if the range is zero or no
    overlapping points exist.
    """
    o = np.array([np.nan if v is None else v for v in obs_curve], dtype=float)
    s = np.array([np.nan if v is None else v for v in sim_curve], dtype=float)
    n = min(len(o), len(s))
    o, s = o[:n], s[:n]
    mask = np.isfinite(o) & np.isfinite(s)
    if not mask.any():
        return {"rmse": None, "nrmse": None, "n": 0}
    diff = o[mask] - s[mask]
    rmse = float(np.sqrt(np.mean(diff ** 2)))
    rng = float(np.nanmax(o[mask]) - np.nanmin(o[mask]))
    nrmse = round(rmse / rng, 4) if rng > 0 else None
    return {"rmse": round(rmse, 4), "nrmse": nrmse, "n": int(mask.sum())}


def compute_skill_scores(
    obs,
    sim,
    threshold: float = 0.1,
    obs_catalog=None,
    sim_catalog=None,
    acf_max_lag: int = 72,
    obs_cache: dict | None = None,
    spatial: bool = True,
) -> dict:
    """Compute a flat table of quantitative obs-vs-sim skill scores.

    Parameters
    ----------
    obs, sim : xr.DataArray
        Precipitation cubes with dims ``(time, y, x)``. They need **not** be
        the same length — every score below is length-robust.
    threshold : float
        Wet/dry intensity threshold.
    obs_catalog, sim_catalog : pd.DataFrame, optional
        Event catalogs (with ``duration_hours`` / ``total_volume``). If given,
        event-level distribution distances are added.
    acf_max_lag : int
        Maximum lag for the autocorrelation RMSE.
    obs_cache : dict, optional
        When scoring many members against the same ``obs``, pass one dict for
        all calls: every observed-side quantity is then computed once and
        reused. The same functions run on the same input, so the scores are
        identical to those without the cache. Do not share a dict across
        different observed records.
    spatial : bool
        If False, skip the spatial-structure and continuity scores (power
        spectrum, variogram, wet-patch size, decorrelation length, centroid
        displacement, temporal increment). The other scores are unchanged.

    Returns
    -------
    dict
        Keys are metric names; values are score dicts / scalars. Designed to be
        dropped straight into a results table.
    """
    # Local imports avoid a hard dependency cycle and keep this module light.
    from .helpers import acf_domain_mean, domain_spell_lengths, wet_fraction

    scores: dict = {}

    def _o(key, fn):
        """Observed-side quantity, computed once per ``obs_cache``."""
        if obs_cache is None:
            return fn()
        k = (key, float(threshold), int(acf_max_lag))
        if k not in obs_cache:
            obs_cache[k] = fn()
        return obs_cache[k]

    # ── Wet fraction (scalar) — PBIAS ────────────────────────────────────
    wf_o = _o("wet_fraction", lambda: wet_fraction(obs, threshold))
    wf_s = wet_fraction(sim, threshold)
    scores["wet_fraction"] = {
        "obs": round(wf_o, 6), "sim": round(wf_s, 6), "pbias_pct": pbias(wf_o, wf_s),
    }

    # ── Hourly wet-hour intensity distribution — KS / Wasserstein ────────
    # Stored sorted: KS and Wasserstein depend only on the sorted samples, and
    # sorting the large observed sample once saves most of their cost per member.
    obs_wet = _o("wet_values_sorted", lambda: np.sort(obs.values[obs.values > threshold]))
    sim_wet = sim.values[sim.values > threshold]
    scores["hourly_intensity"] = distribution_distance(obs_wet, sim_wet)

    # ── Domain wet/dry spell-length distributions — KS / Wasserstein ─────
    so = _o("spells", lambda: domain_spell_lengths(obs, threshold))
    ss = domain_spell_lengths(sim, threshold)
    scores["dry_spell"] = distribution_distance(so["dry"], ss["dry"])
    scores["wet_spell"] = distribution_distance(so["wet"], ss["wet"])

    # ── Autocorrelation curves — RMSE ────────────────────────────────────
    scores["acf_intensity_rmse"] = curve_rmse(
        _o("acf_intensity", lambda: acf_domain_mean(obs, max_lag=acf_max_lag)),
        acf_domain_mean(sim, max_lag=acf_max_lag),
    )
    sim_occ = (sim > threshold).astype(float)
    scores["acf_occurrence_rmse"] = curve_rmse(
        _o("acf_occurrence", lambda: acf_domain_mean((obs > threshold).astype(float), max_lag=acf_max_lag)),
        acf_domain_mean(sim_occ, max_lag=acf_max_lag),
    )

    # ── Diurnal cycle of occurrence — RMSE over 24 hours ─────────────────
    scores["diurnal_occurrence_rmse"] = curve_rmse(
        _o("diurnal", lambda: _diurnal_occurrence(obs, threshold)),
        _diurnal_occurrence(sim, threshold),
    )

    # ── Event-level distributions (optional) ─────────────────────────────
    if obs_catalog is not None and sim_catalog is not None \
            and len(obs_catalog) > 0 and len(sim_catalog) > 0:
        if "duration_hours" in obs_catalog and "duration_hours" in sim_catalog:
            scores["event_duration"] = distribution_distance(
                obs_catalog["duration_hours"].values,
                sim_catalog["duration_hours"].values,
            )
        if "total_volume" in obs_catalog and "total_volume" in sim_catalog:
            scores["event_volume"] = distribution_distance(
                obs_catalog["total_volume"].values,
                sim_catalog["total_volume"].values,
            )

    # ── Spatial structure, continuity, extremes ──────────────────────────
    from .fields import (
        centroid_displacement,
        decorrelation_length,
        duration_maxima,
        intensity_quantiles,
        radial_power_spectrum,
        temporal_increment,
        variogram,
        wet_patch_sizes,
    )

    if spatial:
        # Spatial-structure curve distances
        ps_o = _o("power_spectrum", lambda: radial_power_spectrum(obs, threshold))
        ps_s = radial_power_spectrum(sim, threshold)
        scores["power_spectrum_rmse"] = curve_rmse(ps_o["power"], ps_s["power"])
        vg_o = _o("variogram", lambda: variogram(obs))
        vg_s = variogram(sim)
        scores["variogram_rmse"] = curve_rmse(vg_o["semivariance"], vg_s["semivariance"])

        # Spatial coherence distributions
        scores["wet_patch_size"] = distribution_distance(
            _o("wet_patch", lambda: wet_patch_sizes(obs, threshold)), wet_patch_sizes(sim, threshold))

        # Decorrelation length (scalar)
        dl_o = _o("decorrelation_length", lambda: decorrelation_length(obs))
        dl_s = decorrelation_length(sim)
        scores["decorrelation_length"] = {
            "obs": dl_o, "sim": dl_s, "pbias_pct": pbias(dl_o, dl_s),
        }

        # Continuity
        scores["centroid_displacement"] = distribution_distance(
            _o("centroid_displacement", lambda: centroid_displacement(obs, threshold)),
            centroid_displacement(sim, threshold))
        scores["temporal_increment"] = distribution_distance(
            _o("temporal_increment", lambda: temporal_increment(obs)), temporal_increment(sim))

    # Extremes — high intensity quantiles
    iq_o = _o("intensity_quantiles", lambda: intensity_quantiles(obs, threshold=threshold))
    iq_s = intensity_quantiles(sim, threshold=threshold)
    scores["intensity_quantiles"] = {
        "quantiles": iq_o["quantiles"],
        "obs": iq_o["values"], "sim": iq_s["values"],
        "pbias_pct": [pbias(o, s) for o, s in zip(iq_o["values"], iq_s["values"])],
    }

    # Extremes — D-hour accumulation maxima (IDF-flavoured)
    dx_o = _o("duration_maxima", lambda: duration_maxima(obs))
    dx_s = duration_maxima(sim)
    scores["duration_maxima"] = {
        "durations": dx_o["durations"],
        "obs_max": dx_o["max"], "sim_max": dx_s["max"],
        "max_pbias_pct": [pbias(o, s) for o, s in zip(dx_o["max"], dx_s["max"])],
    }

    return scores


def _diurnal_occurrence(da, threshold: float) -> list[float]:
    """Mean wet-occurrence by hour-of-day (length-24 vector)."""
    occ = (da.mean(dim=["y", "x"]) > threshold)
    grouped = occ.groupby("time.hour").mean()
    hours = grouped["hour"].values
    out = [0.0] * 24
    for h, v in zip(hours, grouped.values):
        out[int(h)] = float(v)
    return out
