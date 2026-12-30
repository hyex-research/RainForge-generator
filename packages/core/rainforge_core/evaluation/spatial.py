"""Spatial field metrics."""

from __future__ import annotations

import numpy as np
import xarray as xr

from .helpers import spatial_correlation_vs_distance


def compute_spatial_metrics(
    obs: xr.DataArray,
    sim: xr.DataArray,
    dist_bins_km: np.ndarray | None = None,
) -> dict:
    """Compare spatial statistics between obs and sim.

    Returns
    -------
    dict with keys:
    - ``mean_field``: obs/sim temporal mean at each (y, x)
    - ``variance_field``: obs/sim temporal variance at each (y, x)
    - ``spatial_correlation``: obs/sim correlation vs distance curves
    """
    # Temporal mean field
    obs_mean = obs.mean(dim="time").values
    sim_mean = sim.mean(dim="time").values

    # Temporal variance field
    obs_var = obs.var(dim="time").values
    sim_var = sim.var(dim="time").values

    y_vals = obs["y"].values.tolist()
    x_vals = obs["x"].values.tolist()

    mean_field = {
        "y": y_vals,
        "x": x_vals,
        "obs": _field_to_list(obs_mean),
        "sim": _field_to_list(sim_mean),
    }

    var_field = {
        "y": y_vals,
        "x": x_vals,
        "obs": _field_to_list(obs_var),
        "sim": _field_to_list(sim_var),
    }

    # Spatial correlation vs distance
    spat_obs = spatial_correlation_vs_distance(obs, dist_bins_km=dist_bins_km)
    spat_sim = spatial_correlation_vs_distance(sim, dist_bins_km=dist_bins_km)

    spatial_corr = {
        "distance_km": spat_obs["distance_km"],
        "obs": spat_obs["correlation"],
        "sim": spat_sim["correlation"],
    }

    return {
        "mean_field": mean_field,
        "variance_field": var_field,
        "spatial_correlation": spatial_corr,
    }


def _field_to_list(arr: np.ndarray) -> list[list[float]]:
    """Convert 2-D array to nested list of rounded floats."""
    return [[round(float(v), 6) for v in row] for row in arr]
