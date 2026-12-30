"""Load precipitation data from netCDF or Zarr."""

from __future__ import annotations

from pathlib import Path

import xarray as xr

from ..exceptions import ValidationError
from .models import DimMapping


def load_dataset(
    path: str,
    variable: str,
    dims: dict[str, str] | DimMapping | None = None,
) -> xr.DataArray:
    """Read a precipitation variable from netCDF or Zarr.

    Parameters
    ----------
    path : str
        Path to a .nc / .nc4 file or a .zarr store.
    variable : str
        Name of the precipitation variable in the file.
    dims : dict or DimMapping, optional
        Mapping from source dimension names to standard names.
        Keys must be ``time``, ``y``, ``x``; values are the source names.
        If *None*, dimensions are assumed to already be named correctly.

    Returns
    -------
    xr.DataArray
        The raw data array with dimensions renamed if mapping was provided.

    Raises
    ------
    ValidationError
        If the file format is unsupported or the variable is not found.

    Example
    -------
    >>> da = load_dataset("precip.nc", variable="tp",
    ...                   dims=DimMapping(time="time", y="lat", x="lon"))
    """
    p = Path(path)
    if p.suffix in (".nc", ".nc4"):
        ds = xr.open_dataset(path, engine="netcdf4")
    elif p.suffix == ".zarr" or p.is_dir():
        ds = xr.open_dataset(path, engine="zarr", consolidated=False)
    else:
        raise ValidationError(f"Unsupported file format: {p.suffix}")

    if variable not in ds.data_vars:
        raise ValidationError(
            f"Variable '{variable}' not found. "
            f"Available: {list(ds.data_vars)}"
        )

    da = ds[variable]

    # Apply dimension mapping (rename source -> standard)
    if dims is not None:
        if isinstance(dims, DimMapping):
            mapping = {"time": dims.time, "y": dims.y, "x": dims.x}
        else:
            mapping = dims
        # Invert: {source_name: standard_name}
        rename = {v: k for k, v in mapping.items() if v != k}
        if rename:
            da = da.rename(rename)

    return da
