"""Geometric variants of a retrieved storm: admissible grid symmetries and a
smooth random deformation, both calibrated on the storms themselves.

A domain-sized library holds a few dozen large storms, so a long synthetic
record must reuse each of them many times. A shift (``transpose.py``) moves a
storm; the two operations here change its shape while keeping everything
local about it (texture, connectivity, hourly evolution, diurnal cycle):

* **Symmetries.** The four grid-preserving symmetries of a rectangular grid
  (identity, mirror across the x axis ``flip_y``, mirror across the y axis
  ``flip_x``, and their product, the 180-degree rotation). The pool defines
  a density of motion directions and of pattern orientations, each observed
  value smeared by its own uncertainty (a slow storm has an ill-defined
  direction, a round storm an ill-defined orientation). A symmetry is
  proposed uniformly and accepted with the ratio of that density at the
  storm's transformed direction and orientation to the density at the
  original ones (a Metropolis step; a rejected proposal leaves the storm as
  it is). The variants therefore keep the pool's distribution of directions
  and orientations: a storm that moves east in a domain where every large
  storm moves east is never reversed, a mirror across its own motion axis
  is accepted as often as proposed, and in a domain without a preferred
  direction every symmetry passes. No preferred direction has to be given:
  the pool defines it. (HMR 52 applies the same idea to the design storm: no
  adjustment for an orientation within 40 degrees of the preferred one.)
  The earlier rule, admissible when any one pool storm covers the
  transformed values, is kept as ``symmetry: cover``; it flattened the
  direction distribution of the variants where the pool had a preferred
  direction.
* **Deformation.** A smooth random displacement field, the elastic
  distortion of image augmentation (Simard et al., 2003): white noise
  smoothed with a Gaussian of width ``scale`` cells, applied to every hour
  alike. The scale is the pool's median half-maximum footprint radius
  (deformations finer than the cores would break them). The amplitude is
  bounded by one rule, the counterpart of the intensity bound: the local
  area of the storm may change by at most a factor ``jacobian_bound`` (2),
  i.e. the Jacobian determinant of the map stays within ``[1/2, 2]``
  everywhere, which also excludes folding. For the drawn field shape the
  largest admissible amplitude follows, and the amplitude is drawn uniformly
  between zero and it (as a shift is drawn uniformly among the admissible
  shifts). The field is resampled nearest-neighbour, so the variant holds
  only values of the source field. The storms themselves give no tighter
  bound: registering a storm against its own next day
  (``self_registration_amplitude``, reported) shows that the daily pattern
  of these storms decorrelates within a day.

Both are drawn from their own seeded streams, so a run is reproducible, and
every record says which symmetry and how much deformation a token received.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Optional

import numpy as np
import pandas as pd
import xarray as xr
from scipy.ndimage import gaussian_filter, map_coordinates

from ..events.features import PEAK_WINDOW_HOURS, rolling_sum
from ..exceptions import ValidationError

SYMMETRIES = ("identity", "flip_y", "flip_x", "rot180")


@dataclass
class AugmentationConfig:
    mode: Literal["off", "tail", "all"] = "tail"
    """Which tokens get a geometric variant: none, tail tokens only (default)
    or every token."""

    symmetry: Literal["auto", "cover", "off", "all"] = "auto"
    """``auto`` (default): a symmetry proposed uniformly and accepted with the
    ratio of the pool's direction and orientation density after to before
    the symmetry (Metropolis), so the variants keep the pool's distribution.
    ``cover``: one symmetry drawn uniformly among those under which the
    transformed direction and orientation are covered by some pool storm
    within its uncertainty (the earlier rule). ``all``: every grid symmetry
    equally likely (isotropic climate). ``off``: identity only."""

    warp: Literal["uniform", "max", "fixed", "off"] = "uniform"
    """``uniform`` (default): a smooth random deformation at the pool's scale
    whose amplitude is drawn uniformly between zero and the largest value the
    Jacobian bound admits for the drawn field. ``max``: always that largest
    value. ``fixed``: the amplitude ``warp_amplitude_cells`` (scaled down if
    the bound requires). ``off``: none."""

    warp_scale_cells: Optional[float] = None
    """Correlation length of the deformation in cells; ``None`` = the pool's
    median half-maximum footprint radius."""

    warp_amplitude_cells: Optional[float] = None
    """``warp: fixed`` only: root-mean-square displacement in cells."""

    jacobian_bound: float = 2.0
    """The local area of the storm changes by at most this factor: the
    Jacobian determinant of the deformation stays within ``[1/bound, bound]``
    everywhere (1 = no change). The same factor as the intensity bound of
    the tail rule."""

    stationary_cells: float = 1.0
    """A storm whose centroid track is shorter than this has no motion
    direction (the grid resolution); every symmetry is then admissible as far
    as motion is concerned."""

    search_cells: Optional[int] = None
    """Block-matching search range of the self-registration; ``None`` = the
    scale."""


# ── symmetries ─────────────────────────────────────────────────────────────
def apply_symmetry_2d(a: np.ndarray, name: str) -> np.ndarray:
    if name == "identity":
        return a
    if name == "flip_y":
        return a[::-1, :]
    if name == "flip_x":
        return a[:, ::-1]
    if name == "rot180":
        return a[::-1, ::-1]
    raise ValidationError(f"unknown symmetry {name!r}; one of {SYMMETRIES}")


def apply_symmetry(v: np.ndarray, name: str) -> np.ndarray:
    """Apply a symmetry to a ``(time, y, x)`` array (same at every hour)."""
    if name == "identity":
        return v
    if name == "flip_y":
        return v[:, ::-1, :]
    if name == "flip_x":
        return v[:, :, ::-1]
    if name == "rot180":
        return v[:, ::-1, ::-1]
    raise ValidationError(f"unknown symmetry {name!r}; one of {SYMMETRIES}")


def symmetry_velocity(vy: float, vx: float, name: str) -> tuple[float, float]:
    """A velocity ``(vy, vx)`` (index units) after the symmetry."""
    if name == "identity":
        return vy, vx
    if name == "flip_y":
        return -vy, vx
    if name == "flip_x":
        return vy, -vx
    if name == "rot180":
        return -vy, -vx
    raise ValidationError(f"unknown symmetry {name!r}; one of {SYMMETRIES}")


def symmetry_axis(phi: float, name: str) -> float:
    """An axis angle ``phi`` in ``[0, pi)`` (from +x towards +y) after the
    symmetry: a mirror maps ``phi`` to ``-phi``, a rotation by 180 degrees
    keeps it."""
    if name in ("identity", "rot180"):
        return float(phi % np.pi)
    if name in ("flip_y", "flip_x"):
        return float((-phi) % np.pi)
    raise ValidationError(f"unknown symmetry {name!r}; one of {SYMMETRIES}")


def _circ_dist(a, b) -> np.ndarray:
    """Distance between directions (radians, period 2 pi)."""
    d = np.abs(np.asarray(a, float) - np.asarray(b, float)) % (2 * np.pi)
    return np.minimum(d, 2 * np.pi - d)


def _axis_dist(a, b) -> np.ndarray:
    """Distance between axes (radians, period pi)."""
    d = np.abs(np.asarray(a, float) - np.asarray(b, float)) % np.pi
    return np.minimum(d, np.pi - d)


# ── storm geometry ─────────────────────────────────────────────────────────
GEOMETRY_COLUMNS = ("event_id", "vy", "vx", "speed_km_h", "track_cells", "direction",
                    "direction_sigma", "axis", "axis_sigma", "coherence", "r_half_cells",
                    "warp_amplitude_cells")


def peak_window_start(v: np.ndarray, window: int = PEAK_WINDOW_HOURS) -> int:
    dm = v.mean(axis=(1, 2))
    if v.shape[0] <= window:
        return 0
    return int(np.argmax(rolling_sum(dm, window)))


def _weighted_slope(t: np.ndarray, y: np.ndarray, w: np.ndarray) -> tuple[float, float]:
    """Weighted least-squares slope of ``y`` on ``t`` and its standard error."""
    W = w.sum()
    if W <= 0 or t.size < 3:
        return 0.0, np.inf
    tm = (w * t).sum() / W
    ym = (w * y).sum() / W
    sxx = (w * (t - tm) ** 2).sum()
    if sxx <= 0:
        return 0.0, np.inf
    b = (w * (t - tm) * (y - ym)).sum() / sxx
    resid = y - ym - b * (t - tm)
    dof = max(t.size - 2, 1)
    s2 = (w * resid ** 2).sum() / W * t.size / dof
    return float(b), float(np.sqrt(s2 / sxx))


def storm_geometry(da: xr.DataArray | np.ndarray, cell_km: tuple[float, float],
                   cfg: AugmentationConfig | None = None, scale_cells: float | None = None) -> dict:
    """Motion, orientation and deformation amplitude of one stored storm.

    Motion: weighted least-squares velocity of the hourly volume-weighted
    centroid (weights = hourly volume), direction from the velocity in km,
    its uncertainty from the regression standard errors, floored at the
    angular resolution of the track. Orientation: principal axis of the peak
    24-hour depth map, its uncertainty ``(pi/2)(1 - coherence)`` with the
    coherence ``(l1 - l2)/(l1 + l2)`` of the weighted covariance.
    """
    cfg = cfg or AugmentationConfig()
    v = np.nan_to_num((da.values if hasattr(da, "values") else np.asarray(da)).astype(float), nan=0.0)
    nt, ny, nx = v.shape
    ky, kx = float(cell_km[0]), float(cell_km[1])
    yy, xx = np.indices((ny, nx))
    w = v.sum(axis=(1, 2))
    wet = w > 0
    out = {"vy": 0.0, "vx": 0.0, "speed_km_h": 0.0, "track_cells": 0.0,
           "direction": 0.0, "direction_sigma": np.pi, "axis": 0.0, "axis_sigma": np.pi / 2,
           "coherence": 0.0, "r_half_cells": 0.0, "warp_amplitude_cells": np.nan}
    if wet.sum() >= 3:
        t = np.arange(nt, dtype=float)[wet]
        cy = (v[wet] * yy).sum(axis=(1, 2)) / w[wet]
        cx = (v[wet] * xx).sum(axis=(1, 2)) / w[wet]
        vy, se_y = _weighted_slope(t, cy, w[wet])
        vx, se_x = _weighted_slope(t, cx, w[wet])
        span = float(t[-1] - t[0])
        track = float(np.hypot(vy, vx) * span)
        vyk, vxk = vy * ky, vx * kx
        speed = float(np.hypot(vyk, vxk))
        direction = float(np.arctan2(vyk, vxk))
        if speed > 0 and np.isfinite(se_y) and np.isfinite(se_x):
            # error propagation of atan2 on the velocity components (km)
            sig = float(np.sqrt((vxk * se_y * ky) ** 2 + (vyk * se_x * kx) ** 2) / speed ** 2)
        else:
            sig = np.pi
        # angular resolution of the track: one cell across its length
        res = float(np.arctan2(1.0, max(track, 1e-9)))
        out.update({"vy": vy, "vx": vx, "speed_km_h": speed, "track_cells": track,
                    "direction": direction,
                    "direction_sigma": float(min(np.pi, max(sig, res)))})
    # orientation of the peak-window depth map
    i0 = peak_window_start(v)
    depth = v[i0:i0 + PEAK_WINDOW_HOURS].sum(axis=0)
    tot = depth.sum()
    if tot > 0:
        my = (depth * yy).sum() / tot
        mx = (depth * xx).sum() / tot
        cyy = (depth * (yy - my) ** 2).sum() / tot
        cxx = (depth * (xx - mx) ** 2).sum() / tot
        cxy = (depth * (yy - my) * (xx - mx)).sum() / tot
        cov = np.array([[cyy, cxy], [cxy, cxx]])
        lam, vec = np.linalg.eigh(cov)                 # ascending
        l2, l1 = float(max(lam[0], 0.0)), float(max(lam[1], 1e-12))
        e = vec[:, 1]                                   # (ey, ex) of the major axis
        axis = float(np.arctan2(e[0], e[1]) % np.pi)
        coh = float((l1 - l2) / (l1 + l2)) if (l1 + l2) > 0 else 0.0
        out.update({"axis": axis, "coherence": coh, "axis_sigma": float(np.pi / 2 * (1.0 - coh))})
        amax = float(depth.max())
        area = float((depth >= 0.5 * amax).sum()) if amax > 0 else 0.0
        out["r_half_cells"] = float(np.sqrt(area / np.pi))
    if scale_cells is not None:
        out["warp_amplitude_cells"] = self_registration_amplitude(v, scale_cells, cfg)
    return out


def pool_geometry(members: pd.DataFrame, event_paths: dict[int, str], cell_km: tuple[float, float],
                  cfg: AugmentationConfig | None = None, event_id_column: str = "event_id") -> pd.DataFrame:
    """Geometry of every pool member (one load per stored event). The
    deformation scale is settled first (pool median half-maximum footprint
    radius, unless given) so that every amplitude is registered at that scale."""
    cfg = cfg or AugmentationConfig()
    from .instantiate import _load_event_slice
    ids = [int(e) for e in members[event_id_column]]
    rows: dict[int, dict] = {}
    shape = None
    for e in ids:                                   # pass 1: motion, orientation, core radius
        da = _load_event_slice(e, event_paths)
        shape = tuple(da.shape[1:])
        rows[e] = storm_geometry(da, cell_km, cfg)
    if cfg.warp_scale_cells is not None:
        scale = float(cfg.warp_scale_cells)
    else:
        rh = np.array([r["r_half_cells"] for r in rows.values()])
        rh = rh[rh > 0]
        scale = float(np.median(rh)) if rh.size else 3.0
    scale = max(scale, 1.0)
    for e in ids:                                   # pass 2 (reload): self-registration at that scale
        v = np.nan_to_num(_load_event_slice(e, event_paths).values.astype(float), nan=0.0)
        rows[e]["warp_amplitude_cells"] = self_registration_amplitude(v, scale, cfg)
    df = pd.DataFrame([{event_id_column: e, **r} for e, r in rows.items()])
    df.attrs["warp_scale_cells"] = scale
    df.attrs["shape"] = shape
    amp = df["warp_amplitude_cells"].to_numpy(dtype=float)
    df.attrs["warp_amplitude_median_cells"] = float(np.nanmedian(amp)) if np.isfinite(amp).any() else 0.0
    return df


def _kappa(sigma) -> np.ndarray:
    """Von Mises concentration for an angular uncertainty ``sigma`` (radians):
    ``1/sigma^2`` for a sharp direction, zero (uniform) at ``sigma >= pi``,
    capped at 100."""
    s = np.asarray(sigma, dtype=float)
    with np.errstate(divide="ignore"):
        k = np.where(s >= np.pi, 0.0, 1.0 / np.maximum(s, 1e-6) ** 2)
    return np.clip(k, 0.0, 100.0)


def _vm_density(theta: float, centers: np.ndarray, kappas: np.ndarray) -> float:
    """Equal-weight von Mises mixture density at ``theta`` (period 2 pi)."""
    if centers.size == 0:
        return 1.0 / (2 * np.pi)
    k = kappas
    # exp(k cos d) / (2 pi I0(k)), computed as exp(k (cos d - 1)) / (2 pi I0e(k)) to stay finite
    from scipy.special import i0e
    d = np.cos(np.asarray(theta, float) - centers) - 1.0
    return float(np.mean(np.exp(k * d) / (2 * np.pi * i0e(k))))


def symmetry_ratios(geom: dict, pool: pd.DataFrame, cfg: AugmentationConfig | None = None,
                    cell_km: tuple[float, float] = (1.0, 1.0)) -> dict[str, float]:
    """For every symmetry, the ratio of the pool's density of motion directions
    and pattern orientations at the storm's transformed values to that at the
    original values (1 for the identity). Directions enter only for a moving
    storm and only from the moving pool storms; orientations (period pi) are
    doubled onto the circle."""
    cfg = cfg or AugmentationConfig()
    ky, kx = float(cell_km[0]), float(cell_km[1])
    moving = pool[pool["track_cells"] >= cfg.stationary_cells]
    dirs = moving["direction"].to_numpy(dtype=float)
    dk = _kappa(moving["direction_sigma"].to_numpy(dtype=float))
    axes = 2.0 * pool["axis"].to_numpy(dtype=float)
    ak = _kappa(2.0 * pool["axis_sigma"].to_numpy(dtype=float))
    s_moving = float(geom["track_cells"]) >= cfg.stationary_cells and dirs.size > 0
    vy0, vx0 = float(geom["vy"]), float(geom["vx"])
    theta0 = float(np.arctan2(vy0 * ky, vx0 * kx))
    phi0 = float(geom["axis"])
    f_dir0 = _vm_density(theta0, dirs, dk) if s_moving else 1.0
    f_ax0 = _vm_density(2.0 * phi0, axes, ak)
    out = {}
    for name in SYMMETRIES:
        r = 1.0
        if s_moving:
            vy, vx = symmetry_velocity(vy0, vx0, name)
            r *= _vm_density(float(np.arctan2(vy * ky, vx * kx)), dirs, dk) / max(f_dir0, 1e-300)
        r *= _vm_density(2.0 * symmetry_axis(phi0, name), axes, ak) / max(f_ax0, 1e-300)
        out[name] = float(r)
    out["identity"] = 1.0
    return out


def draw_symmetry(geom: dict, pool: pd.DataFrame, cfg: AugmentationConfig, rng: np.random.Generator,
                  cell_km: tuple[float, float] = (1.0, 1.0)) -> tuple[str, dict]:
    """One symmetry for a storm under ``cfg.symmetry``. ``auto``: propose one
    of the four uniformly, accept with ``min(1, ratio)``, else identity.
    ``cover``/``all``/``off``: uniform among the admissible ones. The random
    stream is consumed identically (one integer, one uniform) in every mode."""
    j = int(rng.integers(len(SYMMETRIES)))
    u = float(rng.uniform())
    if cfg.symmetry == "auto":
        ratios = symmetry_ratios(geom, pool, cfg, cell_km)
        proposed = SYMMETRIES[j]
        r = ratios[proposed]
        accepted = u < min(1.0, r)
        name = proposed if accepted else "identity"
        return name, {"symmetry": name, "symmetry_proposed": proposed, "symmetry_ratio": float(r),
                      "symmetry_accepted": bool(accepted),
                      "n_admissible_symmetries": int(sum(1 for v in ratios.values() if v >= 1.0)),
                      "admissible_symmetries": [k for k, v in ratios.items() if v >= 1.0]}
    adm = admissible_symmetries(geom, pool, cfg, cell_km)
    name = str(adm[j % len(adm)]) if len(adm) == len(SYMMETRIES) else str(adm[int(u * len(adm)) % len(adm)])
    return name, {"symmetry": name, "n_admissible_symmetries": len(adm), "admissible_symmetries": list(adm)}


def admissible_symmetries(geom: dict, pool: pd.DataFrame, cfg: AugmentationConfig | None = None,
                          cell_km: tuple[float, float] = (1.0, 1.0)) -> list[str]:
    """Coverage rule (``symmetry: cover``): the symmetries under which the
    storm's motion direction and pattern orientation stay within what some
    pool storm has shown, each within its uncertainty. Identity is always in.
    ``auto`` returns the symmetries whose density ratio is at least one."""
    cfg = cfg or AugmentationConfig()
    if cfg.symmetry == "off":
        return ["identity"]
    if cfg.symmetry == "all":
        return list(SYMMETRIES)
    if cfg.symmetry == "auto":
        return [k for k, v in symmetry_ratios(geom, pool, cfg, cell_km).items() if v >= 1.0]
    if cfg.symmetry != "cover":
        raise ValidationError(f"unknown symmetry mode {cfg.symmetry!r}; use 'auto', 'cover', 'off' or 'all'")
    ky, kx = float(cell_km[0]), float(cell_km[1])
    moving = pool[pool["track_cells"] >= cfg.stationary_cells]
    dirs = moving["direction"].to_numpy(dtype=float)
    dsig = moving["direction_sigma"].to_numpy(dtype=float)
    axes = pool["axis"].to_numpy(dtype=float)
    asig = pool["axis_sigma"].to_numpy(dtype=float)
    s_moving = float(geom["track_cells"]) >= cfg.stationary_cells
    out = []
    for name in SYMMETRIES:
        ok = True
        if s_moving and dirs.size:
            vy, vx = symmetry_velocity(float(geom["vy"]), float(geom["vx"]), name)
            theta = float(np.arctan2(vy * ky, vx * kx))
            ok &= bool(np.any(_circ_dist(theta, dirs) <= dsig + float(geom["direction_sigma"])))
        if axes.size:
            phi = symmetry_axis(float(geom["axis"]), name)
            ok &= bool(np.any(_axis_dist(phi, axes) <= asig + float(geom["axis_sigma"])))
        if ok or name == "identity":
            out.append(name)
    return out


# ── deformation ────────────────────────────────────────────────────────────
def jacobian_det(uy: np.ndarray, ux: np.ndarray) -> np.ndarray:
    """Determinant of the Jacobian of ``(y, x) -> (y + uy, x + ux)``."""
    duy_dy, duy_dx = np.gradient(uy)
    dux_dy, dux_dx = np.gradient(ux)
    return (1.0 + duy_dy) * (1.0 + dux_dx) - duy_dx * dux_dy


def _jacobian_ok(u: np.ndarray, bound: float) -> bool:
    J = jacobian_det(u[0], u[1])
    return bool(J.min() >= 1.0 / bound and J.max() <= bound)


def max_admissible_amplitude(unit: np.ndarray, bound: float, upper: float = 64.0) -> float:
    """Largest multiple of the unit-rms field ``unit`` (2, ny, nx) whose
    Jacobian determinant stays within ``[1/bound, bound]`` everywhere: the
    admissible amplitudes form an interval from zero, found by bisection on
    its upper end."""
    if bound <= 1.0:
        return 0.0
    lo, hi = 0.0, float(upper)
    if _jacobian_ok(unit * hi, bound):
        return hi
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if _jacobian_ok(unit * mid, bound):
            lo = mid
        else:
            hi = mid
    return lo


def sample_warp(shape: tuple[int, int], scale_cells: float, rng: np.random.Generator,
                jacobian_bound: float = 2.0, draw: str = "uniform",
                amplitude_cells: float | None = None) -> tuple[np.ndarray, np.ndarray, dict]:
    """A smooth zero-mean random displacement field ``(uy, ux)`` in cells
    with Gaussian correlation scale ``scale_cells``. Its shape is drawn, the
    largest amplitude whose Jacobian determinant stays within
    ``[1/jacobian_bound, jacobian_bound]`` follows from it, and the amplitude
    is drawn uniformly between zero and that (``draw="uniform"``), set to it
    (``"max"``) or to ``amplitude_cells`` (``"fixed"``, scaled down if the
    bound requires). The record gives the amplitude (rms, cells), the largest
    admissible one, the fraction used and the Jacobian range. The random
    stream is consumed identically under every rule."""
    ny, nx = shape
    noise = rng.standard_normal((2, ny, nx))
    frac = float(rng.uniform())
    info = {"warp_amplitude_cells": 0.0, "warp_amplitude_max_cells": 0.0, "warp_fraction": 0.0,
            "warp_scale_cells": float(scale_cells), "warp_jacobian_min": 1.0,
            "warp_jacobian_max": 1.0, "warp_scaled_down": 0}
    if draw == "off":
        return np.zeros(shape), np.zeros(shape), info
    if draw not in ("uniform", "max", "fixed"):
        raise ValidationError(f"unknown warp draw {draw!r}; use 'uniform', 'max', 'fixed' or 'off'")
    u = np.stack([gaussian_filter(noise[i], sigma=float(scale_cells), mode="reflect") for i in range(2)])
    u -= u.mean(axis=(1, 2), keepdims=True)
    rms = float(np.sqrt((u ** 2).mean()))
    if rms <= 0:
        return np.zeros(shape), np.zeros(shape), info
    unit = u / rms
    amax = max_admissible_amplitude(unit, float(jacobian_bound))
    info["warp_amplitude_max_cells"] = float(amax)
    if draw == "uniform":
        amp = frac * amax
    elif draw == "max":
        amp = amax
    else:
        if amplitude_cells is None or not np.isfinite(amplitude_cells) or amplitude_cells < 0:
            raise ValidationError("warp 'fixed' needs a finite non-negative amplitude_cells")
        amp = float(amplitude_cells)
        if amp > amax:
            amp = amax
            info["warp_scaled_down"] = 1
    if amp <= 0:
        return np.zeros(shape), np.zeros(shape), info
    u = unit * amp
    J = jacobian_det(u[0], u[1])
    info.update({"warp_amplitude_cells": float(np.sqrt((u ** 2).mean())),
                 "warp_fraction": float(amp / amax) if amax > 0 else 0.0,
                 "warp_jacobian_min": float(J.min()), "warp_jacobian_max": float(J.max())})
    return u[0], u[1], info


def warp_field(v: np.ndarray, uy: np.ndarray, ux: np.ndarray) -> np.ndarray:
    """Pull back a ``(time, y, x)`` array through the map: ``out[t, y, x] =
    v[t, y + uy, x + ux]``, the same at every hour, by nearest-neighbour
    resampling (mirrored beyond the edges). Every value of the variant is a
    value of the source field, so the hourly marginal and the grid-scale
    variance are kept; bilinear interpolation halved the grid-scale variance
    of real storms and raised their lag-one spatial correlation from 0.82 to
    0.88 at any amplitude, because a sub-cell offset averages neighbouring
    cells everywhere."""
    nt, ny, nx = v.shape
    if uy.shape != (ny, nx) or ux.shape != (ny, nx):
        raise ValidationError(f"displacement shape {uy.shape} != field {(ny, nx)}")
    if not (np.any(uy) or np.any(ux)):
        return v
    yy, xx = np.indices((ny, nx), dtype=float)
    coords = [yy + uy, xx + ux]
    out = np.empty_like(v)
    for t in range(nt):
        out[t] = map_coordinates(v[t], coords, order=0, mode="reflect")
    return out


def _best_shift(a: np.ndarray, b: np.ndarray, r: int) -> tuple[int, int, float]:
    """Integer shift ``(dy, dx)`` within ``r`` maximizing the zero-mean
    correlation of ``a`` with ``b`` moved by it (overlap only)."""
    ny, nx = a.shape
    best = (0, 0, -np.inf)
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            y0, y1 = max(0, -dy), ny - max(0, dy)
            x0, x1 = max(0, -dx), nx - max(0, dx)
            if y1 - y0 < 2 or x1 - x0 < 2:
                continue
            aa = a[y0:y1, x0:x1]
            bb = b[y0 + dy:y1 + dy, x0 + dx:x1 + dx]
            if aa.std() <= 0 or bb.std() <= 0:
                continue
            c = float(((aa - aa.mean()) * (bb - bb.mean())).mean() / (aa.std() * bb.std()))
            if c > best[2] or (c == best[2] and (abs(dy) + abs(dx)) < (abs(best[0]) + abs(best[1]))):
                best = (dy, dx, c)
    return best


def self_registration_amplitude(v: np.ndarray, scale_cells: float,
                                cfg: AugmentationConfig | None = None) -> float:
    """How much a storm reshapes itself within half a day, in cells: the two
    halves of its peak 24-hour window (or of the whole event, when shorter)
    are block-matched (blocks of ``scale_cells``) after their common advection
    is removed; the result is the volume-weighted root-mean-square residual
    displacement. NaN when the storm is too short or too dry to register."""
    cfg = cfg or AugmentationConfig()
    nt, ny, nx = v.shape
    if nt < 4:
        return np.nan
    i0 = peak_window_start(v)
    n = min(PEAK_WINDOW_HOURS, nt - i0)
    h = n // 2
    a = v[i0:i0 + h].sum(axis=0)
    b = v[i0 + h:i0 + n].sum(axis=0)
    if a.sum() <= 0 or b.sum() <= 0 or a.std() <= 0 or b.std() <= 0:
        return np.nan
    r = int(cfg.search_cells) if cfg.search_cells is not None else int(max(1, round(scale_cells)))
    gy, gx, _ = _best_shift(a, b, r)
    bsz = int(max(2, round(scale_cells)))
    res, wts = [], []
    for y0 in range(0, ny, bsz):
        for x0 in range(0, nx, bsz):
            y1, x1 = min(ny, y0 + bsz), min(nx, x0 + bsz)
            if y1 - y0 < 2 or x1 - x0 < 2:
                continue
            blk = a[y0:y1, x0:x1]
            wb = float(blk.sum())
            if wb <= 0 or blk.std() <= 0:
                continue
            # the block of a, placed where the global advection puts it in b, searched locally
            best = (0, 0, -np.inf)
            for dy in range(-r, r + 1):
                for dx in range(-r, r + 1):
                    sy, sx = y0 + gy + dy, x0 + gx + dx
                    ey, ex = sy + (y1 - y0), sx + (x1 - x0)
                    if sy < 0 or sx < 0 or ey > ny or ex > nx:
                        continue
                    bb = b[sy:ey, sx:ex]
                    if bb.std() <= 0:
                        continue
                    c = float(((blk - blk.mean()) * (bb - bb.mean())).mean() / (blk.std() * bb.std()))
                    if c > best[2] or (c == best[2] and abs(dy) + abs(dx) < abs(best[0]) + abs(best[1])):
                        best = (dy, dx, c)
            if np.isfinite(best[2]):
                res.append(best[0] ** 2 + best[1] ** 2)
                wts.append(wb)
    if not res:
        return np.nan
    res, wts = np.asarray(res, float), np.asarray(wts, float)
    return float(np.sqrt((wts * res).sum() / wts.sum() / 2.0))     # per component


def summarize_augmentation(records: list[dict]) -> dict:
    """Counts of the symmetries and the deformation statistics over records."""
    recs = [r for r in records if r.get("symmetry") is not None]
    if not recs:
        return {"n_augmented": 0}
    syms = {s: int(sum(1 for r in recs if r["symmetry"] == s)) for s in SYMMETRIES}
    amp = np.array([r.get("warp_amplitude_cells", 0.0) for r in recs], float)
    amax = np.array([r.get("warp_amplitude_max_cells", 0.0) for r in recs], float)
    jmin = np.array([r.get("warp_jacobian_min", 1.0) for r in recs], float)
    jmax = np.array([r.get("warp_jacobian_max", 1.0) for r in recs], float)
    nadm = np.array([r.get("n_admissible_symmetries", 1) for r in recs], float)
    return {"n_augmented": len(recs), "symmetry_counts": syms,
            "n_admissible_symmetries_mean": float(nadm.mean()),
            "warp_amplitude_cells": {"median": float(np.median(amp)), "p90": float(np.percentile(amp, 90)),
                                     "max": float(amp.max()), "frac_zero": float(np.mean(amp <= 0))},
            "warp_amplitude_max_cells": {"median": float(np.median(amax)), "max": float(amax.max())},
            "warp_jacobian": {"min": float(jmin.min()), "max": float(jmax.max())},
            "n_warp_scaled_down": int(sum(1 for r in recs if r.get("warp_scaled_down", 0)))}
