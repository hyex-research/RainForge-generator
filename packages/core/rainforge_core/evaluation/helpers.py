"""Shared helper functions for evaluation metrics."""

from __future__ import annotations

import numpy as np
import pandas as pd
import xarray as xr


# ---------------------------------------------------------------------------
# Wet/dry helpers
# ---------------------------------------------------------------------------

def wet_mask(da: xr.DataArray, threshold: float = 0.1) -> xr.DataArray:
    """Boolean mask where precipitation exceeds *threshold*.

    Parameters
    ----------
    da : xr.DataArray
        Precipitation array with dims ``(time, y, x)``.
    threshold : float
        Intensity threshold (same unit as *da*).

    Returns
    -------
    xr.DataArray
        Boolean array with the same shape as *da*.
    """
    return da > threshold


def wet_fraction(da: xr.DataArray, threshold: float = 0.1) -> float:
    """Fraction of all ``(time, y, x)`` cells that are wet.

    Parameters
    ----------
    da : xr.DataArray
        Precipitation array.
    threshold : float
        Intensity threshold.

    Returns
    -------
    float
        Value in ``[0, 1]``.
    """
    return float((da > threshold).mean())


# ---------------------------------------------------------------------------
# Spell lengths
# ---------------------------------------------------------------------------

def spell_lengths(wet_series: np.ndarray) -> dict[str, np.ndarray]:
    """Compute wet and dry spell length arrays from a 1-D boolean series.

    Parameters
    ----------
    wet_series : np.ndarray
        1-D boolean array. True = wet, False = dry.

    Returns
    -------
    dict[str, np.ndarray]
        Keys ``"wet"`` and ``"dry"``, each an int array of spell lengths.

    Example
    -------
    >>> spell_lengths(np.array([False, True, True, False]))
    {'wet': array([2]), 'dry': array([1, 1])}
    """
    if len(wet_series) == 0:
        return {"wet": np.array([], dtype=int), "dry": np.array([], dtype=int)}

    changes = np.diff(wet_series.astype(int))
    starts = np.concatenate([[0], np.where(changes != 0)[0] + 1])
    ends = np.concatenate([starts[1:], [len(wet_series)]])
    lengths = ends - starts
    states = wet_series[starts]

    return {
        "wet": lengths[states],
        "dry": lengths[~states],
    }


def domain_spell_lengths(
    da: xr.DataArray,
    threshold: float = 0.1,
) -> dict[str, np.ndarray]:
    """Compute domain-level wet/dry spell lengths.

    A timestep is classified as wet if the spatial domain mean exceeds
    *threshold*.

    Parameters
    ----------
    da : xr.DataArray
        Precipitation array with dims ``(time, y, x)``.
    threshold : float
        Intensity threshold applied to the domain mean.

    Returns
    -------
    dict[str, np.ndarray]
        Keys ``"wet"`` and ``"dry"``, each an int array of spell lengths.
    """
    domain_mean = da.mean(dim=["y", "x"]).values
    wet_ts = domain_mean > threshold
    return spell_lengths(wet_ts)


# ---------------------------------------------------------------------------
# Histogram helper
# ---------------------------------------------------------------------------

def histogram_data(
    values: np.ndarray,
    bins: int | np.ndarray = 50,
    density: bool = True,
) -> dict[str, list]:
    """Compute histogram and return as a chart-ready dict.

    Parameters
    ----------
    values : np.ndarray
        1-D array of values (NaN/Inf are dropped).
    bins : int or np.ndarray
        Number of bins or explicit bin edges.
    density : bool
        If True, normalize to a probability density.

    Returns
    -------
    dict[str, list]
        Keys: ``bin_centers``, ``bin_edges``, ``values``.
    """
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return {"bin_centers": [], "bin_edges": [], "values": []}
    with np.errstate(invalid="ignore"):
        counts, edges = np.histogram(values, bins=bins, density=density)
    counts = np.nan_to_num(counts, nan=0.0)
    centers = 0.5 * (edges[:-1] + edges[1:])
    return {
        "bin_centers": [round(float(c), 4) for c in centers],
        "bin_edges": [round(float(e), 4) for e in edges],
        "values": [round(float(v), 6) for v in counts],
    }


# ---------------------------------------------------------------------------
# Monthly climatology
# ---------------------------------------------------------------------------

def monthly_mean(da: xr.DataArray) -> dict[str, list]:
    """Domain-mean precipitation grouped by calendar month.

    Parameters
    ----------
    da : xr.DataArray
        Precipitation array with a ``time`` dimension.

    Returns
    -------
    dict[str, list]
        Keys: ``months`` (1–12), ``values`` (monthly mean precipitation).
    """
    monthly = da.mean(dim=["y", "x"]).groupby("time.month").mean()
    return {
        "months": list(range(1, 13)),
        "values": [
            round(float(monthly.sel(month=m)), 4) if m in monthly.month.values else 0.0
            for m in range(1, 13)
        ],
    }


# ---------------------------------------------------------------------------
# Temporal autocorrelation
# ---------------------------------------------------------------------------

def acf_domain_mean(
    da: xr.DataArray,
    max_lag: int = 72,
) -> np.ndarray:
    """Autocorrelation of the domain-mean time series up to *max_lag*.

    Parameters
    ----------
    da : xr.DataArray
        Precipitation or binary wet/dry array with dims ``(time, y, x)``.
    max_lag : int
        Maximum lag in hours.

    Returns
    -------
    np.ndarray
        Shape ``(max_lag + 1,)`` with ``acf[0] = 1.0``.
    """
    ts = da.mean(dim=["y", "x"]).values.astype(float)
    ts = ts - np.nanmean(ts)
    ts = np.nan_to_num(ts, nan=0.0)
    n = len(ts)
    var = np.dot(ts, ts) / n
    if var == 0:
        return np.ones(max_lag + 1)

    acf = np.zeros(max_lag + 1)
    acf[0] = 1.0
    for lag in range(1, max_lag + 1):
        acf[lag] = np.dot(ts[:-lag], ts[lag:]) / (n - lag) / var
    return acf


# ---------------------------------------------------------------------------
# Spatial correlation vs distance
# ---------------------------------------------------------------------------

def _haversine(
    lat1: np.ndarray,
    lon1: np.ndarray,
    lat2: np.ndarray,
    lon2: np.ndarray,
) -> np.ndarray:
    """Great-circle distance in km between two points (degrees)."""
    R = 6371.0
    lat1, lat2 = np.radians(lat1), np.radians(lat2)
    dlat = lat2 - lat1
    dlon = np.radians(lon2 - lon1)
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return R * 2 * np.arcsin(np.sqrt(a))


MAX_PAIR_CELLS = 900
"""Pairwise spatial metrics use at most this many cells. Grids with more cells
(e.g. 60x60 or 90x90 for the domain-size experiment) use a fixed, seeded random
subset, the same for every field on that grid, so observed and synthetic stay
like for like; a 30x30 grid (900 cells) uses every cell, unchanged."""


def pair_cell_subset(ny: int, nx: int, max_cells: int = MAX_PAIR_CELLS,
                     seed: int = 12345) -> np.ndarray | None:
    """Flat indices of the cells to use, or None to use all of them."""
    n = ny * nx
    if n <= max_cells:
        return None
    rng = np.random.default_rng([seed, ny, nx])
    return np.sort(rng.choice(n, size=max_cells, replace=False))


def spatial_correlation_vs_distance(
    da: xr.DataArray,
    n_timesteps: int = 500,
    dist_bins_km: np.ndarray | None = None,
    seed: int = 0,
) -> dict[str, list]:
    """Pairwise spatial correlation binned by inter-point distance.

    Subsamples timesteps for speed. Correlation is computed per grid-cell
    pair using Pearson's r (via ``pandas.DataFrame.corr``), then averaged
    within each distance bin.

    Parameters
    ----------
    da : xr.DataArray
        Precipitation array with dims ``(time, y, x)``.
    n_timesteps : int
        Maximum number of timesteps to subsample.
    dist_bins_km : np.ndarray, optional
        Bin edges in km. Default: ``np.arange(0, 200, 10)``.
    seed : int
        Random seed for timestep subsampling.

    Returns
    -------
    dict[str, list]
        Keys: ``distance_km`` (bin centers), ``correlation`` (mean r per bin,
        *None* where no pairs exist).
    """
    if dist_bins_km is None:
        dist_bins_km = np.arange(0, 200, 10)

    rng = np.random.default_rng(seed)
    nt = da.sizes["time"]
    idx = rng.choice(nt, size=min(n_timesteps, nt), replace=False)
    sub = da.isel(time=sorted(idx)).values  # (T, Y, X)

    y_vals = da["y"].values.astype(float)
    x_vals = da["x"].values.astype(float)
    yy, xx = np.meshgrid(y_vals, x_vals, indexing="ij")
    lat_flat = yy.ravel()
    lon_flat = xx.ravel()

    T, Y, X = sub.shape
    flat = sub.reshape(T, Y * X)
    keep = pair_cell_subset(Y, X)
    if keep is not None:
        flat = flat[:, keep]
        lat_flat = lat_flat[keep]
        lon_flat = lon_flat[keep]

    df = pd.DataFrame(flat)
    corr = df.corr(min_periods=50).values

    d = _haversine(lat_flat[:, None], lon_flat[:, None],
                   lat_flat[None, :], lon_flat[None, :])

    iu = np.triu_indices(len(lat_flat), k=1)
    d_flat = d[iu]
    c_flat = corr[iu]

    centers = 0.5 * (dist_bins_km[:-1] + dist_bins_km[1:])
    mean_corr: list[float | None] = []
    for i in range(len(dist_bins_km) - 1):
        mask = (d_flat >= dist_bins_km[i]) & (d_flat < dist_bins_km[i + 1]) & np.isfinite(c_flat)
        mean_corr.append(float(np.nanmean(c_flat[mask])) if mask.any() else None)

    return {
        "distance_km": [round(float(c), 2) for c in centers],
        "correlation": mean_corr,
    }
