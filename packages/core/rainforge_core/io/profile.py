"""Compute dataset summary profiles."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import xarray as xr

from .models import DatasetProfile, MonthlyStats


def profile_dataset(da: xr.DataArray) -> DatasetProfile:
    """Compute a summary profile of a normalized precipitation DataArray.

    The input must have dimensions (time, y, x).
    """
    from ..exceptions import ValidationError

    if set(da.dims) != {"time", "y", "x"}:
        raise ValidationError(
            f"Expected dims (time, y, x), got {da.dims}. "
            "Run normalize_dataset first."
        )

    time = da["time"].values
    time_start = str(np.datetime_as_string(time[0], unit="s"))
    time_end = str(np.datetime_as_string(time[-1], unit="s"))

    # Time resolution
    if len(time) > 1:
        median_step = np.median(np.diff(time))
        time_step = str(median_step)
    else:
        time_step = "N/A"

    # Spatial resolution
    y_vals = da["y"].values.astype(float)
    x_vals = da["x"].values.astype(float)
    dy = float(np.median(np.abs(np.diff(y_vals)))) if len(y_vals) > 1 else 0.0
    dx = float(np.median(np.abs(np.diff(x_vals)))) if len(x_vals) > 1 else 0.0

    # Missing ratio
    total = da.size
    missing = int(np.isnan(da.values).sum())
    missing_ratio = missing / total if total > 0 else 0.0

    # Monthly statistics
    monthly: list[MonthlyStats] = []
    grouped = da.groupby("time.month")
    for month, group in grouped:
        vals = group.values
        monthly.append(
            MonthlyStats(
                month=int(month),
                min=float(np.nanmin(vals)),
                max=float(np.nanmax(vals)),
                mean=float(np.nanmean(vals)),
            )
        )

    return DatasetProfile(
        shape=da.shape,
        dtype=str(da.dtype),
        time_start=time_start,
        time_end=time_end,
        time_step=time_step,
        spatial_resolution=(dy, dx),
        missing_ratio=round(missing_ratio, 6),
        monthly_stats=monthly,
        unit=da.attrs.get("units"),
    )


def save_profile_json(profile: DatasetProfile, path: str) -> None:
    """Serialize a DatasetProfile to JSON."""
    from dataclasses import asdict

    out = asdict(profile)
    # Convert tuple to list for JSON
    out["shape"] = list(out["shape"])
    out["spatial_resolution"] = list(out["spatial_resolution"])

    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n")
