"""Spatial-structure, space-time continuity, and extreme-value field metrics.

These complement the bulk distribution/event/spatial metrics with diagnostics a
reviewer of a space-time rainfall generator will expect, and with the tools to
quantify the inter-event continuity that simple hard-stitching does not model:

Spatial structure
  - ``radial_power_spectrum``  — radially-averaged 2-D spectral *shape* (texture
    / scale structure), normalized so obs and sim are comparable in shape.
  - ``variogram``             — semivariance vs great-circle distance.
  - ``wet_patch_sizes``       — connected wet-region sizes per timestep.
  - ``decorrelation_length``  — distance at which spatial correlation drops to 1/e.

Space-time continuity
  - ``centroid_displacement`` — hop of the intensity-weighted storm centroid
    between consecutive wet timesteps (storm "velocity").
  - ``temporal_increment``    — domain-mean |R(t+1) - R(t)|; a hard stitch seam
    shows up as a heavy tail relative to observations.

Extremes
  - ``intensity_quantiles``   — high quantiles (90/99/99.9) of wet intensity.
  - ``duration_maxima``       — max & q99 of D-hour accumulations (IDF-flavoured).

Every function operates on a single ``(time, y, x)`` cube and is length-robust,
so it works directly in the ensemble protocol.
"""

from __future__ import annotations

import numpy as np
import xarray as xr
from scipy import ndimage

from .helpers import _haversine, spatial_correlation_vs_distance, pair_cell_subset


# ---------------------------------------------------------------------------
# Spatial structure
# ---------------------------------------------------------------------------

def radial_power_spectrum(
    da: xr.DataArray,
    threshold: float = 0.1,
    n_bins: int = 8,
    n_timesteps: int = 500,
    seed: int = 0,
) -> dict:
    """Radially-averaged 2-D power spectrum (normalized spectral shape).

    The per-timestep field is de-meaned, FFT'd, its power radially binned by
    wavenumber magnitude, averaged over (wet) timesteps, then normalized to sum
    to one. The normalized shape isolates spatial *texture/scale* from overall
    magnitude (which the mean/variance fields already capture).
    """
    vals = da.values
    dm = vals.mean(axis=(1, 2))
    finite = ~np.isnan(vals).any(axis=(1, 2))
    wet_idx = np.where((dm > threshold) & finite)[0]
    if wet_idx.size == 0:
        wet_idx = np.where(finite)[0]
    if wet_idx.size == 0:
        wet_idx = np.arange(vals.shape[0])
    rng = np.random.default_rng(seed)
    sel = rng.choice(wet_idx, size=min(n_timesteps, wet_idx.size), replace=False)

    ny, nx = vals.shape[1], vals.shape[2]
    ky = np.fft.fftfreq(ny)
    kx = np.fft.fftfreq(nx)
    kr = np.sqrt(np.add.outer(ky ** 2, kx ** 2))  # (ny, nx)

    psum = np.zeros((ny, nx), dtype=float)
    for t in sel:
        f = vals[t] - vals[t].mean()
        psum += np.abs(np.fft.fft2(f)) ** 2
    psum /= len(sel)

    kbins = np.linspace(0, float(kr.max()) + 1e-12, n_bins + 1)
    centers = 0.5 * (kbins[:-1] + kbins[1:])
    power = []
    for i in range(n_bins):
        m = (kr >= kbins[i]) & (kr < kbins[i + 1])
        power.append(float(psum[m].mean()) if m.any() else np.nan)
    power = np.array(power)
    total = np.nansum(power)
    if total > 0:
        power = power / total
    return {
        "wavenumber": [round(float(c), 5) for c in centers],
        "power": [None if not np.isfinite(p) else round(float(p), 6) for p in power],
    }


def variogram(
    da: xr.DataArray,
    dist_bins_km: np.ndarray | None = None,
    n_timesteps: int = 300,
    seed: int = 0,
) -> dict:
    """Mean semivariance ``0.5*E[(R_i-R_j)^2]`` vs great-circle distance bin."""
    if dist_bins_km is None:
        dist_bins_km = np.arange(0, 200, 10)
    vals = da.values
    rng = np.random.default_rng(seed)
    nt = vals.shape[0]
    # Skip fully/partly-missing frames so NaNs don't poison the bins.
    finite = ~np.isnan(vals).any(axis=(1, 2))
    pool = np.where(finite)[0]
    if pool.size == 0:
        pool = np.arange(nt)
    sel = rng.choice(pool, size=min(n_timesteps, pool.size), replace=False)

    y = da["y"].values.astype(float)
    x = da["x"].values.astype(float)
    yy, xx = np.meshgrid(y, x, indexing="ij")
    lat = yy.ravel()
    lon = xx.ravel()
    keep = pair_cell_subset(len(y), len(x))
    if keep is not None:
        lat, lon = lat[keep], lon[keep]
    d = _haversine(lat[:, None], lon[:, None], lat[None, :], lon[None, :])
    iu = np.triu_indices(len(lat), k=1)
    d_flat = d[iu]

    centers = 0.5 * (dist_bins_km[:-1] + dist_bins_km[1:])
    bin_idx = np.digitize(d_flat, dist_bins_km) - 1
    sv_sum = np.zeros(len(centers))
    sv_cnt = np.zeros(len(centers))
    for t in sel:
        flat = vals[t].ravel()
        if keep is not None:
            flat = flat[keep]
        sv = 0.5 * (flat[iu[0]] - flat[iu[1]]) ** 2
        for b in range(len(centers)):
            m = bin_idx == b
            if m.any():
                sv_sum[b] += sv[m].sum()
                sv_cnt[b] += m.sum()
    semiv = [
        round(float(sv_sum[b] / sv_cnt[b]), 6) if sv_cnt[b] > 0 else None
        for b in range(len(centers))
    ]
    return {"distance_km": [round(float(c), 2) for c in centers], "semivariance": semiv}


def wet_patch_sizes(
    da: xr.DataArray,
    threshold: float = 0.1,
    n_timesteps: int = 5000,
    seed: int = 0,
) -> np.ndarray:
    """Sizes (cell counts) of connected wet regions, pooled over (wet) timesteps.

    A 4-connectivity labelling is applied to each ``R > threshold`` frame. The
    size distribution measures spatial clustering/coherence of the field.
    """
    vals = da.values
    dm = vals.mean(axis=(1, 2))
    wet_idx = np.where(dm > threshold)[0]
    if wet_idx.size == 0:
        return np.array([], dtype=float)
    rng = np.random.default_rng(seed)
    sel = rng.choice(wet_idx, size=min(n_timesteps, wet_idx.size), replace=False)
    sizes: list[int] = []
    for t in sel:
        lab, n = ndimage.label(vals[t] > threshold)
        if n > 0:
            counts = np.bincount(lab.ravel())[1:]  # drop background label 0
            sizes.extend(int(c) for c in counts)
    return np.array(sizes, dtype=float)


def decorrelation_length(
    da: xr.DataArray,
    threshold_corr: float | None = None,
    **corr_kwargs,
) -> float | None:
    """Distance (km) at which the spatial correlation curve first drops to 1/e.

    Linearly interpolates between the bracketing distance bins. Returns ``None``
    if the curve never crosses the threshold.
    """
    if threshold_corr is None:
        threshold_corr = 1.0 / np.e
    sc = spatial_correlation_vs_distance(da, **corr_kwargs)
    d = np.array(sc["distance_km"], dtype=float)
    c = np.array([np.nan if v is None else v for v in sc["correlation"]], dtype=float)
    ok = np.isfinite(c)
    d, c = d[ok], c[ok]
    for i in range(len(c) - 1):
        if c[i] >= threshold_corr >= c[i + 1]:
            # linear interpolation for the crossing distance
            f = (c[i] - threshold_corr) / (c[i] - c[i + 1]) if c[i] != c[i + 1] else 0.0
            return round(float(d[i] + f * (d[i + 1] - d[i])), 3)
    return None


# ---------------------------------------------------------------------------
# Space-time continuity
# ---------------------------------------------------------------------------

def _centroid_series(da: xr.DataArray, threshold: float):
    """Intensity-weighted centroid (cy, cx) per timestep; NaN on dry steps."""
    vals = da.values
    y = da["y"].values.astype(float)
    x = da["x"].values.astype(float)
    yy, xx = np.meshgrid(y, x, indexing="ij")
    w = np.where(vals > threshold, vals, 0.0)
    s = w.sum(axis=(1, 2))
    with np.errstate(invalid="ignore", divide="ignore"):
        cy = (w * yy).sum(axis=(1, 2)) / s
        cx = (w * xx).sum(axis=(1, 2)) / s
    cy[s <= 0] = np.nan
    cx[s <= 0] = np.nan
    return cy, cx


def centroid_displacement(da: xr.DataArray, threshold: float = 0.1) -> np.ndarray:
    """Distance the storm centroid hops between consecutive wet timesteps.

    Gaps (a dry step on either side) yield NaN and are dropped, so only
    wet→wet transitions contribute. A physically continuous storm produces
    small, smooth displacements; independently-placed events produce large jumps.
    """
    cy, cx = _centroid_series(da, threshold)
    disp = np.sqrt(np.diff(cy) ** 2 + np.diff(cx) ** 2)
    return disp[np.isfinite(disp)]


def temporal_increment(da: xr.DataArray) -> np.ndarray:
    """Domain-mean absolute frame-to-frame change ``|R(t+1)-R(t)|``.

    A discontinuity-free sequence has a light-tailed increment distribution;
    hard concatenation at event seams injects large jumps, fattening the tail.
    This is the generic, obs-comparable proxy for stitch-seam artifacts.
    """
    dm = np.nan_to_num(da.mean(dim=["y", "x"]).values.astype(float), nan=0.0)
    return np.abs(np.diff(dm))


# ---------------------------------------------------------------------------
# Extremes
# ---------------------------------------------------------------------------

def intensity_quantiles(
    da: xr.DataArray,
    quantiles: tuple[float, ...] = (90.0, 99.0, 99.9),
    wet_only: bool = True,
    threshold: float = 0.1,
) -> dict:
    """High quantiles of (wet) intensity, in physical units."""
    v = da.values.ravel()
    v = v[np.isfinite(v)]
    if wet_only:
        v = v[v > threshold]
    if v.size == 0:
        return {"quantiles": list(quantiles), "values": [None] * len(quantiles)}
    vals = [round(float(np.percentile(v, q)), 4) for q in quantiles]
    return {"quantiles": list(quantiles), "values": vals}


def duration_maxima(
    da: xr.DataArray,
    durations: tuple[int, ...] = (1, 3, 6, 12, 24),
) -> dict:
    """Max and 99th-percentile of D-hour accumulated domain-mean precipitation.

    An IDF-flavoured diagnostic: across an ensemble (or observed years) the
    distribution of these maxima yields intensity–duration–frequency curves.
    """
    dm = np.nan_to_num(da.mean(dim=["y", "x"]).values.astype(float), nan=0.0)
    kernel_max, kernel_q99 = [], []
    used = []
    for D in durations:
        if D <= 1:
            acc = dm
        elif D <= len(dm):
            acc = np.convolve(dm, np.ones(D), mode="valid")
        else:
            continue
        used.append(int(D))
        kernel_max.append(round(float(acc.max()), 4))
        kernel_q99.append(round(float(np.percentile(acc, 99)), 4))
    return {"durations": used, "max": kernel_max, "q99": kernel_q99}
