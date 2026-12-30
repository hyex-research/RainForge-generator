"""Event-level comparison metrics."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .helpers import histogram_data


def compute_event_metrics(
    obs_catalog: pd.DataFrame,
    sim_catalog: pd.DataFrame,
) -> dict:
    """Compare observed and simulated event catalogs.

    Both DataFrames must have at least ``duration_hours`` and
    ``total_volume`` columns.

    Returns a nested dict with histograms and summary statistics.
    """
    metrics: dict = {}

    # Duration distribution
    obs_dur = obs_catalog["duration_hours"].values.astype(float)
    sim_dur = sim_catalog["duration_hours"].values.astype(float)
    dur_bins = np.arange(0, max(obs_dur.max(), sim_dur.max()) + 5, 3)
    metrics["duration_histogram"] = {
        "obs": histogram_data(obs_dur, bins=dur_bins),
        "sim": histogram_data(sim_dur, bins=dur_bins),
    }
    metrics["duration_summary"] = {
        "obs": _summary(obs_dur),
        "sim": _summary(sim_dur),
    }

    # Total volume distribution
    obs_vol = obs_catalog["total_volume"].values.astype(float)
    sim_vol = sim_catalog["total_volume"].values.astype(float)
    vol_max = max(np.percentile(obs_vol, 99), np.percentile(sim_vol, 99))
    vol_bins = np.linspace(0, vol_max, 40)
    metrics["volume_histogram"] = {
        "obs": histogram_data(obs_vol, bins=vol_bins),
        "sim": histogram_data(sim_vol, bins=vol_bins),
    }
    metrics["volume_summary"] = {
        "obs": _summary(obs_vol),
        "sim": _summary(sim_vol),
    }

    # Event count
    metrics["event_count"] = {
        "obs": len(obs_catalog),
        "sim": len(sim_catalog),
    }

    # Seasonal distribution (if available)
    if "season" in obs_catalog.columns and "season" in sim_catalog.columns:
        obs_sc = obs_catalog["season"].value_counts(normalize=True).to_dict()
        sim_sc = sim_catalog["season"].value_counts(normalize=True).to_dict()
        all_seasons = sorted(set(list(obs_sc) + list(sim_sc)))
        metrics["seasonal_fraction"] = {
            "seasons": all_seasons,
            "obs": [round(obs_sc.get(s, 0.0), 4) for s in all_seasons],
            "sim": [round(sim_sc.get(s, 0.0), 4) for s in all_seasons],
        }

    return metrics


def _summary(arr: np.ndarray) -> dict:
    return {
        "count": len(arr),
        "mean": round(float(np.mean(arr)), 2),
        "median": round(float(np.median(arr)), 2),
        "std": round(float(np.std(arr)), 2),
        "min": round(float(np.min(arr)), 2),
        "max": round(float(np.max(arr)), 2),
    }
