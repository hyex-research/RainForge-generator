"""Ensemble evaluation: compare an observed *climatology* against the
*dispersion band* of many synthetic realizations.

A single synthetic year tells you almost nothing about a stochastic generator,
and comparing it to a single (arbitrary) observed year confounds model error
with interannual variability. This module instead:

- uses the **full observed record** as the distributional reference (not a
  truncated slice), and reports the **observed interannual band** (per-year
  spread) for statistics that vary year-to-year;
- aggregates a list of synthetic realizations into an **ensemble band**
  (mean and a percentile envelope) for every statistic;
- reports **quantitative skill scores** (KS / Wasserstein / PBIAS / RMSE)
  aggregated across the ensemble.

The headline check for a paper is whether the observed value/curve falls inside
the synthetic ensemble band (and vice-versa).
"""

from __future__ import annotations

import warnings

import numpy as np
import xarray as xr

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
from .helpers import (
    acf_domain_mean,
    domain_spell_lengths,
    histogram_data,
    monthly_mean,
    wet_fraction,
)
from .scores import _diurnal_occurrence, compute_skill_scores


# ---------------------------------------------------------------------------
# Band aggregation
# ---------------------------------------------------------------------------

def _band(rows, lo: float = 5.0, hi: float = 95.0) -> dict:
    """Aggregate a list of equal-length sequences into mean + percentile band.

    ``rows`` may contain scalars (→ scalar band) or 1-D sequences (→ per-index
    band). None/NaN entries are ignored position-wise.
    """
    arr = np.array([
        [np.nan if v is None else v for v in (r if np.ndim(r) else [r])]
        for r in rows
    ], dtype=float)
    if arr.size == 0:
        return {"mean": None, "lo": None, "hi": None, "n": 0}
    scalar = arr.shape[1] == 1
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        mean = np.nanmean(arr, axis=0)
        plo = np.nanpercentile(arr, lo, axis=0)
        phi = np.nanpercentile(arr, hi, axis=0)

    def fmt(a):
        a = np.where(np.isfinite(a), a, None)
        out = [None if v is None else round(float(v), 6) for v in np.atleast_1d(a)]
        return out[0] if scalar else out

    return {"mean": fmt(mean), "lo": fmt(plo), "hi": fmt(phi), "n": int(arr.shape[0])}


# ---------------------------------------------------------------------------
# Per-member fixed-bin curves
# ---------------------------------------------------------------------------

def _member_curves(da: xr.DataArray, bins: dict, threshold: float, acf_max_lag: int,
                   spatial: bool = True) -> dict:
    """Compute one realization's curves on the shared fixed bins.

    With ``spatial=False`` the spatial-structure and continuity curves are not
    computed; every other curve is computed exactly as with ``spatial=True``.
    """
    wet = da.values[da.values > threshold]
    spells = domain_spell_lengths(da, threshold)
    occ = (da > threshold).astype(float)
    out = {
        "wet_fraction": wet_fraction(da, threshold),
        "hourly_intensity": histogram_data(wet, bins=bins["intensity"], density=True)["values"],
        "dry_spell": histogram_data(spells["dry"].astype(float), bins=bins["spell"], density=True)["values"],
        "wet_spell": histogram_data(spells["wet"].astype(float), bins=bins["spell"], density=True)["values"],
        "monthly_climatology": monthly_mean(da)["values"],
        "acf_intensity": [float(v) for v in acf_domain_mean(da, max_lag=acf_max_lag)],
        "acf_occurrence": [float(v) for v in acf_domain_mean(occ, max_lag=acf_max_lag)],
        "diurnal_occurrence": _diurnal_occurrence(da, threshold),
        # extremes
        "intensity_quantiles": intensity_quantiles(da, threshold=threshold)["values"],
        "duration_maxima": duration_maxima(da)["max"],
    }
    if not spatial:
        return out
    out.update({
        # spatial structure
        "power_spectrum": radial_power_spectrum(da, threshold)["power"],
        "variogram": variogram(da)["semivariance"],
        "wet_patch": histogram_data(wet_patch_sizes(da, threshold), bins=bins["patch"], density=True)["values"],
        "decorrelation_length": decorrelation_length(da),
        # space-time continuity
        "centroid_displacement": histogram_data(centroid_displacement(da, threshold), bins=bins["centroid"], density=True)["values"],
        "temporal_increment": histogram_data(temporal_increment(da), bins=bins["increment"], density=True)["values"],
    })
    return out


def _obs_year_subsets(obs: xr.DataArray) -> list[xr.DataArray]:
    """Split the observed record into per-calendar-year DataArrays."""
    years = np.unique(obs["time"].dt.year.values)
    subs = []
    for y in years:
        sub = obs.sel(time=obs["time"].dt.year == int(y))
        if sub.sizes["time"] > 0:
            subs.append(sub)
    return subs


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def compute_ensemble_metrics(
    obs: xr.DataArray,
    sims: list[xr.DataArray],
    threshold: float = 0.1,
    acf_max_lag: int = 72,
    band: tuple[float, float] = (5.0, 95.0),
    obs_catalog=None,
    sim_catalogs=None,
    spatial: bool = True,
) -> dict:
    """Compare the observed climatology to a synthetic ensemble.

    Parameters
    ----------
    obs : xr.DataArray
        Full observed record ``(time, y, x)`` — NOT truncated.
    sims : list[xr.DataArray]
        Synthetic realizations (e.g. >= 24 one-year cubes).
    threshold : float
        Wet/dry intensity threshold.
    acf_max_lag : int
        Maximum autocorrelation lag.
    band : (lo, hi)
        Percentiles for the dispersion envelope.
    obs_catalog, sim_catalogs : optional
        Observed event catalog (full record) and a list of per-member synthetic
        catalogs, for event-level distance scores. Each needs ``duration_hours``
        and ``total_volume``.
    spatial : bool
        If False, skip the spatial-structure and continuity diagnostics
        (power spectrum, variogram, wet-patch size, decorrelation length,
        centroid displacement, temporal increment): their sections are empty
        and their scores absent. Every other quantity is computed by the same
        code on the same input, so it is identical to a ``spatial=True`` run.

    Returns
    -------
    dict
        JSON-serializable ensemble report (see module docstring).
    """
    if not sims:
        raise ValueError("compute_ensemble_metrics requires at least one realization")
    lo, hi = band

    # ── Shared fixed bins (from the observed record, so members are comparable) ─
    obs_wet = obs.values[obs.values > threshold]
    int_hi = float(np.percentile(obs_wet, 99.5)) if obs_wet.size else 1.0

    bins = {
        "intensity": np.linspace(0, max(int_hi, 1e-6), 60),
        "spell": np.arange(0, 80, 2),
    }
    if spatial:
        patch_obs = wet_patch_sizes(obs, threshold)
        patch_hi = int(patch_obs.max()) + 2 if patch_obs.size else 12
        disp_obs = centroid_displacement(obs, threshold)
        disp_hi = float(np.percentile(disp_obs, 99)) if disp_obs.size else 1.0
        incr_obs = temporal_increment(obs)
        incr_hi = float(np.percentile(incr_obs, 99)) if incr_obs.size else 1.0
        bins.update({
            "patch": np.arange(0, min(patch_hi, 99) + 1),
            "centroid": np.linspace(0, max(disp_hi, 1e-6), 30),
            "increment": np.linspace(0, max(incr_hi, 1e-6), 30),
        })
    intensity_centers = histogram_data(obs_wet, bins=bins["intensity"], density=True)["bin_centers"]
    spell_centers = histogram_data(np.array([0.0]), bins=bins["spell"], density=True)["bin_centers"]
    if spatial:
        patch_centers = histogram_data(np.array([0.0]), bins=bins["patch"], density=True)["bin_centers"]
        centroid_centers = histogram_data(np.array([0.0]), bins=bins["centroid"], density=True)["bin_centers"]
        increment_centers = histogram_data(np.array([0.0]), bins=bins["increment"], density=True)["bin_centers"]

        # Reference axes for the structure curves
        ps_axis = radial_power_spectrum(obs, threshold)["wavenumber"]
        vg_axis = variogram(obs)["distance_km"]
    iq_axis = intensity_quantiles(obs, threshold=threshold)["quantiles"]
    dm_axis = duration_maxima(obs)["durations"]

    # ── Observed reference (full record) ─────────────────────────────────
    obs_ref = _member_curves(obs, bins, threshold, acf_max_lag, spatial)

    # ── Observed interannual band (per calendar year) ────────────────────
    obs_years = _obs_year_subsets(obs)
    obs_year_curves = [_member_curves(y, bins, threshold, acf_max_lag, spatial) for y in obs_years]

    def obs_year_band(key):
        return _band([c[key] for c in obs_year_curves], lo, hi)

    # ── Synthetic ensemble ───────────────────────────────────────────────
    sim_curves = [_member_curves(s, bins, threshold, acf_max_lag, spatial) for s in sims]

    def sim_band(key):
        return _band([c[key] for c in sim_curves], lo, hi)

    distribution = {
        "wet_fraction": {
            "obs": round(obs_ref["wet_fraction"], 6),
            "obs_year_band": obs_year_band("wet_fraction"),
            "sim_band": sim_band("wet_fraction"),
        },
        "hourly_intensity": {
            "bin_centers": intensity_centers,
            "obs": obs_ref["hourly_intensity"],
            "sim_band": sim_band("hourly_intensity"),
        },
        "dry_spell": {
            "bin_centers": spell_centers,
            "obs": obs_ref["dry_spell"],
            "sim_band": sim_band("dry_spell"),
        },
        "wet_spell": {
            "bin_centers": spell_centers,
            "obs": obs_ref["wet_spell"],
            "sim_band": sim_band("wet_spell"),
        },
        "monthly_climatology": {
            "months": list(range(1, 13)),
            "obs": obs_ref["monthly_climatology"],
            "obs_year_band": obs_year_band("monthly_climatology"),
            "sim_band": sim_band("monthly_climatology"),
        },
        "acf_intensity": {
            "lags": list(range(acf_max_lag + 1)),
            "obs": obs_ref["acf_intensity"],
            "sim_band": sim_band("acf_intensity"),
        },
        "acf_occurrence": {
            "lags": list(range(acf_max_lag + 1)),
            "obs": obs_ref["acf_occurrence"],
            "sim_band": sim_band("acf_occurrence"),
        },
        "diurnal_occurrence": {
            "hours": list(range(24)),
            "obs": obs_ref["diurnal_occurrence"],
            "obs_year_band": obs_year_band("diurnal_occurrence"),
            "sim_band": sim_band("diurnal_occurrence"),
        },
    }

    # ── Spatial structure ────────────────────────────────────────────────
    spatial_sec = {} if not spatial else {
        "power_spectrum": {
            "wavenumber": ps_axis,
            "obs": obs_ref["power_spectrum"],
            "sim_band": sim_band("power_spectrum"),
        },
        "variogram": {
            "distance_km": vg_axis,
            "obs": obs_ref["variogram"],
            "sim_band": sim_band("variogram"),
        },
        "wet_patch_size": {
            "bin_centers": patch_centers,
            "obs": obs_ref["wet_patch"],
            "sim_band": sim_band("wet_patch"),
        },
        "decorrelation_length_km": {
            "obs": obs_ref["decorrelation_length"],
            "obs_year_band": obs_year_band("decorrelation_length"),
            "sim_band": sim_band("decorrelation_length"),
        },
    }

    # ── Space-time continuity (inter-event / seam diagnostics) ───────────
    continuity = {} if not spatial else {
        "centroid_displacement": {
            "bin_centers": centroid_centers,
            "obs": obs_ref["centroid_displacement"],
            "sim_band": sim_band("centroid_displacement"),
        },
        "temporal_increment": {
            "bin_centers": increment_centers,
            "obs": obs_ref["temporal_increment"],
            "sim_band": sim_band("temporal_increment"),
        },
    }

    # ── Extremes (IDF-flavoured) ─────────────────────────────────────────
    extremes = {
        "intensity_quantiles": {
            "quantiles": iq_axis,
            "obs": obs_ref["intensity_quantiles"],
            "obs_year_band": obs_year_band("intensity_quantiles"),
            "sim_band": sim_band("intensity_quantiles"),
        },
        "duration_maxima": {
            "durations": dm_axis,
            "obs": obs_ref["duration_maxima"],
            "obs_year_band": obs_year_band("duration_maxima"),
            "sim_band": sim_band("duration_maxima"),
        },
    }

    # ── Event count: per-year obs vs per-member sim (like-for-like rates) ─
    event = {}
    if obs_catalog is not None and sim_catalogs is not None:
        obs_counts_per_year = _obs_event_counts_per_year(obs_catalog)
        sim_counts = [len(c) for c in sim_catalogs]
        event["event_count"] = {
            "obs_per_year_band": _band(obs_counts_per_year, lo, hi),
            "obs_total": int(len(obs_catalog)),
            "obs_n_years": int(len(obs_counts_per_year)),
            "sim_band": _band(sim_counts, lo, hi),
        }

    # ── Skill scores aggregated across the ensemble ──────────────────────
    score_rows = []
    obs_cache: dict = {}            # observed-side quantities, computed once for all members
    for i, s in enumerate(sims):
        oc = obs_catalog
        sc = sim_catalogs[i] if sim_catalogs is not None and i < len(sim_catalogs) else None
        score_rows.append(compute_skill_scores(
            obs, s, threshold=threshold,
            obs_catalog=oc, sim_catalog=sc, acf_max_lag=acf_max_lag, obs_cache=obs_cache,
            spatial=spatial,
        ))
    scores = _aggregate_scores(score_rows, lo, hi)

    return {
        "n_members": len(sims),
        "threshold": threshold,
        "band_percentiles": [lo, hi],
        "distribution": distribution,
        "spatial": spatial_sec,
        "continuity": continuity,
        "extremes": extremes,
        "event": event,
        "scores": scores,
    }


def _obs_event_counts_per_year(catalog) -> list[int]:
    """Number of observed events per calendar year (needs ``start_time``/``month``)."""
    import pandas as pd
    if "start_time" in catalog.columns:
        years = pd.to_datetime(catalog["start_time"]).dt.year
        return [int(c) for c in years.value_counts().sort_index().values]
    return [int(len(catalog))]


# Flat numeric leaves extracted from each member's skill-score dict.
_SCORE_LEAVES = [
    ("wet_fraction_pbias_pct", ("wet_fraction", "pbias_pct")),
    ("hourly_intensity_ks", ("hourly_intensity", "ks")),
    ("hourly_intensity_wasserstein", ("hourly_intensity", "wasserstein")),
    ("dry_spell_ks", ("dry_spell", "ks")),
    ("wet_spell_ks", ("wet_spell", "ks")),
    ("acf_intensity_rmse", ("acf_intensity_rmse", "rmse")),
    ("acf_occurrence_rmse", ("acf_occurrence_rmse", "rmse")),
    ("diurnal_occurrence_rmse", ("diurnal_occurrence_rmse", "rmse")),
    ("event_duration_ks", ("event_duration", "ks")),
    ("event_volume_ks", ("event_volume", "ks")),
    ("event_volume_wasserstein", ("event_volume", "wasserstein")),
    # spatial structure
    ("power_spectrum_rmse", ("power_spectrum_rmse", "rmse")),
    ("variogram_rmse", ("variogram_rmse", "rmse")),
    ("wet_patch_size_ks", ("wet_patch_size", "ks")),
    ("decorrelation_length_pbias_pct", ("decorrelation_length", "pbias_pct")),
    # continuity
    ("centroid_displacement_ks", ("centroid_displacement", "ks")),
    ("temporal_increment_ks", ("temporal_increment", "ks")),
    ("temporal_increment_wasserstein", ("temporal_increment", "wasserstein")),
]


def _aggregate_scores(rows, lo, hi) -> dict:
    out = {}
    for label, path in _SCORE_LEAVES:
        vals = []
        for r in rows:
            node = r
            ok = True
            for k in path:
                if isinstance(node, dict) and k in node:
                    node = node[k]
                else:
                    ok = False
                    break
            if ok and node is not None:
                vals.append(node)
        if vals:
            out[label] = _band(vals, lo, hi)
    return out
