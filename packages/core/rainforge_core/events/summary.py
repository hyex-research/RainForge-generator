"""Compute per-timestep domain-level summaries."""

from __future__ import annotations

import numpy as np
import xarray as xr

from .models import EventExtractionConfig, TimestepSummary


def compute_timestep_summaries(
    da: xr.DataArray,
    config: EventExtractionConfig,
) -> list[TimestepSummary]:
    """Compute domain-wide summary statistics for each timestep.

    Parameters
    ----------
    da : xr.DataArray
        Precipitation array with dims (time, y, x).
    config : EventExtractionConfig
        Only ``threshold`` and ``wet_fraction_threshold`` are used here.

    Returns
    -------
    list[TimestepSummary]
        One entry per timestep, ordered chronologically.
    """
    threshold = config.threshold
    wet_frac_thresh = config.wet_fraction_threshold
    times = da["time"].values
    vals = da.values  # (T, Y, X)
    n_cells = vals.shape[1] * vals.shape[2]

    y_coords = da["y"].values.astype(float)
    x_coords = da["x"].values.astype(float)
    # Broadcast for centroid calculation
    yy, xx = np.meshgrid(y_coords, x_coords, indexing="ij")

    summaries: list[TimestepSummary] = []
    for i in range(len(times)):
        frame = vals[i]  # (Y, X)
        wet_mask = frame > threshold          # NaN > threshold -> False
        n_wet = int(wet_mask.sum())
        wet_frac = n_wet / n_cells

        is_wet = wet_frac > wet_frac_thresh
        # A fully-missing (all-NaN) frame is treated as dry (0), consistent with
        # the wet/dry threshold above. This avoids NaN features when an event
        # bridges missing hours (e.g. with a large max_gap).
        if np.all(np.isnan(frame)):
            domain_mean = total_volume = peak = 0.0
        else:
            domain_mean = float(np.nanmean(frame))
            total_volume = float(np.nansum(frame))
            peak = float(np.nanmax(frame))

        cy, cx = None, None
        if n_wet > 0:
            weights = frame[wet_mask]
            w_sum = weights.sum()
            if w_sum > 0:
                cy = float((yy[wet_mask] * weights).sum() / w_sum)
                cx = float((xx[wet_mask] * weights).sum() / w_sum)

        summaries.append(TimestepSummary(
            time=times[i],
            is_wet=is_wet,
            domain_mean=domain_mean,
            total_volume=total_volume,
            wet_area_fraction=wet_frac,
            peak_intensity=peak,
            centroid_y=cy,
            centroid_x=cx,
        ))

    return summaries
