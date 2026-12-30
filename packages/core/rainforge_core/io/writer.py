"""Save normalized datasets to standard Zarr format."""

from __future__ import annotations

from pathlib import Path

import xarray as xr


def save_project_dataset(da: xr.DataArray, project_path: str) -> str:
    """Save a normalized DataArray to the project's standard Zarr store.

    Parameters
    ----------
    da : xr.DataArray
        Normalized precipitation array with dims (time, y, x).
    project_path : str
        Directory where the Zarr store will be created.

    Returns
    -------
    str
        Absolute path to the saved Zarr store.
    """
    p = Path(project_path)
    zarr_path = p / "normalized.zarr"
    p.mkdir(parents=True, exist_ok=True)

    ds = da.to_dataset(name=da.name or "precip")
    ds.to_zarr(str(zarr_path), mode="w", consolidated=False)

    return str(zarr_path.resolve())
