"""Hourly distribution and temporal metrics."""

from __future__ import annotations

import numpy as np
import xarray as xr

from .helpers import (
    acf_domain_mean,
    domain_spell_lengths,
    histogram_data,
    monthly_mean,
    wet_fraction,
)


def compute_distribution_metrics(
    obs: xr.DataArray,
    sim: xr.DataArray,
    threshold: float = 0.1,
    acf_max_lag: int = 72,
) -> dict:
    """Compare hourly precipitation distributions between obs and sim.

    Returns a nested dict with the following keys:

    - ``wet_fraction``: obs/sim wet-hour fractions
    - ``hourly_histogram``: obs/sim histograms of wet-hour intensities
    - ``dry_spell_histogram``: obs/sim dry spell length distributions
    - ``wet_spell_histogram``: obs/sim wet spell length distributions
    - ``monthly_climatology``: obs/sim monthly mean domain precipitation
    - ``acf_intensity``: obs/sim autocorrelation of domain-mean intensity
    - ``acf_occurrence``: obs/sim autocorrelation of domain-mean wet flag
    """
    # Wet fraction
    wf_obs = wet_fraction(obs, threshold)
    wf_sim = wet_fraction(sim, threshold)

    # Hourly intensity histogram (wet hours only)
    obs_wet = obs.values[obs.values > threshold]
    sim_wet = sim.values[sim.values > threshold]
    combined = np.concatenate([obs_wet, sim_wet]) if len(sim_wet) > 0 else obs_wet
    bins = np.linspace(0, float(np.percentile(combined, 99.5)), 60)
    hist_obs = histogram_data(obs_wet, bins=bins)
    hist_sim = histogram_data(sim_wet, bins=bins)

    # Spell lengths (domain-level)
    spells_obs = domain_spell_lengths(obs, threshold)
    spells_sim = domain_spell_lengths(sim, threshold)

    spell_bins = np.arange(0, 80, 2)
    dry_hist_obs = histogram_data(spells_obs["dry"].astype(float), bins=spell_bins, density=True)
    dry_hist_sim = histogram_data(spells_sim["dry"].astype(float), bins=spell_bins, density=True)
    wet_hist_obs = histogram_data(spells_obs["wet"].astype(float), bins=spell_bins, density=True)
    wet_hist_sim = histogram_data(spells_sim["wet"].astype(float), bins=spell_bins, density=True)

    # Monthly climatology
    monthly_obs = monthly_mean(obs)
    monthly_sim = monthly_mean(sim)

    # Temporal autocorrelation — intensity
    acf_int_obs = acf_domain_mean(obs, max_lag=acf_max_lag)
    acf_int_sim = acf_domain_mean(sim, max_lag=acf_max_lag)

    # Temporal autocorrelation — occurrence (binary)
    obs_occ = (obs > threshold).astype(float)
    sim_occ = (sim > threshold).astype(float)
    acf_occ_obs = acf_domain_mean(obs_occ, max_lag=acf_max_lag)
    acf_occ_sim = acf_domain_mean(sim_occ, max_lag=acf_max_lag)

    lags = list(range(acf_max_lag + 1))

    return {
        "wet_fraction": {"obs": round(wf_obs, 6), "sim": round(wf_sim, 6)},
        "hourly_histogram": {"obs": hist_obs, "sim": hist_sim},
        "dry_spell_histogram": {"obs": dry_hist_obs, "sim": dry_hist_sim},
        "wet_spell_histogram": {"obs": wet_hist_obs, "sim": wet_hist_sim},
        "monthly_climatology": {"obs": monthly_obs, "sim": monthly_sim},
        "acf_intensity": {
            "lags": lags,
            "obs": [round(float(v), 6) for v in acf_int_obs],
            "sim": [round(float(v), 6) for v in acf_int_sim],
        },
        "acf_occurrence": {
            "lags": lags,
            "obs": [round(float(v), 6) for v in acf_occ_obs],
            "sim": [round(float(v), 6) for v in acf_occ_sim],
        },
    }
