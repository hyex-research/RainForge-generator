"""Validate and normalize precipitation DataArrays."""

from __future__ import annotations

import numpy as np
import xarray as xr

from ..exceptions import ValidationError
from .models import NormalizeConfig


def _validate(da: xr.DataArray, config: NormalizeConfig) -> None:
    """Run basic validation checks on the data array."""
    mapping = config.dim_mapping

    # Resolve which names to look for (source names before rename)
    src_time = mapping.time
    src_y = mapping.y
    src_x = mapping.x

    # Check dimensionality
    if da.ndim != 3:
        raise ValidationError(
            f"Expected 3D data (time, y, x), got {da.ndim}D with dims {da.dims}"
        )

    # Check that required dims exist (either source or standard names)
    for role, src in [("time", src_time), ("y", src_y), ("x", src_x)]:
        if src not in da.dims and role not in da.dims:
            raise ValidationError(
                f"Dimension for '{role}' not found. "
                f"Expected '{src}' or '{role}' in {da.dims}"
            )

    # Determine the actual time dimension name present
    time_dim = src_time if src_time in da.dims else "time"

    # Time must be monotonically increasing
    time_vals = da[time_dim].values
    diffs = np.diff(time_vals.astype("int64"))
    if not np.all(diffs > 0):
        if np.any(diffs == 0):
            raise ValidationError("Time dimension contains duplicate values")
        raise ValidationError("Time dimension is not monotonically increasing")


def normalize_dataset(
    da: xr.DataArray,
    config: NormalizeConfig | None = None,
) -> xr.DataArray:
    """Validate and normalize a precipitation DataArray.

    Steps:
    1. Validate: 3D, time exists & monotonic, no duplicate times.
    2. Rename dimensions to ``time``, ``y``, ``x``.
    3. Rename variable to ``precip``.
    4. Attach unit as an attribute.

    Returns a new DataArray; the input is not modified.
    """
    if config is None:
        config = NormalizeConfig()

    _validate(da, config)

    mapping = config.dim_mapping
    rename = {}
    if mapping.time != "time" and mapping.time in da.dims:
        rename[mapping.time] = "time"
    if mapping.y != "y" and mapping.y in da.dims:
        rename[mapping.y] = "y"
    if mapping.x != "x" and mapping.x in da.dims:
        rename[mapping.x] = "x"

    out = da.rename(rename) if rename else da.copy()
    out.name = config.variable_name

    if config.unit:
        out.attrs["units"] = config.unit

    return out
