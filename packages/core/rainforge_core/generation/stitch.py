"""Stitch instantiated events into a continuous time-space cube."""

from __future__ import annotations

import numpy as np
import pandas as pd
import xarray as xr


def stitch_events(
    sequence: pd.DataFrame,
    instantiated: list[xr.DataArray],
    start_time: str | np.datetime64,
    end_time: str | np.datetime64,
) -> xr.DataArray:
    """Concatenate instantiated event fields onto a target hourly time axis.

    Dry gaps between events are filled with zeros.

    Parameters
    ----------
    sequence : pd.DataFrame
        Generated event sequence with columns ``start_time``, ``end_time``,
        ``duration_hours``, ``gap_before_hours``. Must align 1:1 with
        *instantiated*.
    instantiated : list[xr.DataArray]
        One DataArray per event, each with dims ``(time, y, x)``.
    start_time, end_time : datetime-like
        Bounds of the output time axis (hourly).

    Returns
    -------
    xr.DataArray
        Full precipitation cube with dims ``(time, y, x)``, hourly resolution,
        dry gaps filled with 0.
    """
    t0 = np.datetime64(start_time, "ns")
    t1 = np.datetime64(end_time, "ns")

    # Build the target hourly time axis
    total_hours = int((t1 - t0) / np.timedelta64(1, "h")) + 1
    time_axis = t0 + np.arange(total_hours, dtype="timedelta64[1h]")

    # Use the spatial grid from the first event
    ref = instantiated[0]
    y_coords = ref["y"].values
    x_coords = ref["x"].values

    # Allocate output filled with zeros (dry)
    cube = np.zeros((total_hours, len(y_coords), len(x_coords)), dtype="float32")

    for i, (_, row) in enumerate(sequence.iterrows()):
        ev_start = np.datetime64(row["start_time"], "ns")
        ev_da = instantiated[i]
        ev_hours = ev_da.sizes["time"]

        # Compute offset in the output array
        offset = int((ev_start - t0) / np.timedelta64(1, "h"))

        # Clip to fit within output bounds
        src_start = max(0, -offset)
        dst_start = max(0, offset)
        n_copy = min(ev_hours - src_start, total_hours - dst_start)

        if n_copy > 0:
            cube[dst_start: dst_start + n_copy] = ev_da.values[src_start: src_start + n_copy]

    return xr.DataArray(
        cube,
        dims=["time", "y", "x"],
        coords={"time": time_axis, "y": y_coords, "x": x_coords},
        name="precip",
    )
