"""Stochastic storm transposition within the generation domain.

A retrieved storm field is shifted as a whole by an integer number of grid
cells ``(dy, dx)``, the same shift at every hour, so its evolution is kept and
only its position changes (no rotation, no deformation). What leaves the
domain is dropped; the strip that is vacated is filled with the storm's own
field mirrored across the new edge (or left dry).

The default rule has a single number in it. Every shift is a candidate
(``radius_mode: domain``), one is drawn **uniformly** among the admissible
ones (classical stochastic storm transposition places a storm uniformly in its
transposition region), and admissible means only that at least
``min_retained_volume`` of the storm's accumulation stays inside the domain,
i.e. at most ``1 - min_retained_volume`` of the field is filled. The
climatology is not a constraint but a **multiplier**: after the shift the
field is multiplied cell by cell by ``C(y, x) / C(y - dy, x - dx)``, where
``C`` is the per-cell mean rate of the observed record (smoothed), so a storm
moved onto a wetter part of the domain gets wetter there and one moved off a
ridge gets drier, the way a storm catalog is adjusted for spatial
heterogeneity in storm transposition. On a homogeneous domain the multiplier
is close to one everywhere.

The earlier rules remain available for comparison: a radius scaled with the
storm's footprint or fixed in km (``radius_mode``), a zero-centred Gaussian
kernel that prefers small shifts (``placement: kernel``), and the climatology
as a hard constraint on the anchor's ``ln C`` (``climatology: tolerance``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional

import numpy as np
import xarray as xr

from ..exceptions import ValidationError

TranspositionMode = Literal["off", "tail", "all"]


@dataclass
class TranspositionConfig:
    mode: TranspositionMode = "off"
    """``off``: no shift. ``tail``: shift only tokens handled by the tail rule.
    ``all``: shift every token (tail tokens with the tail radius, the rest with
    the ordinary radius)."""

    # ── shift radius, in km ──────────────────────────────────────────────
    # A radius in grid cells means different distances on different grids, and
    # on a regular lat-lon grid a different distance north-south than east-west,
    # so the radius is a distance and candidate shifts are measured in km.
    radius_mode: Literal["domain", "footprint", "fixed"] = "domain"
    """``domain`` (default): no radius; every shift the other constraints admit
    is a candidate (the candidate box is the domain itself). ``footprint``: the
    radius scales with the storm, R = factor x the equivalent radius of its
    footprint (cells whose accumulation is at least ``footprint_fraction`` of
    the storm's maximum), clipped to [radius_min_km, radius_max_km]. ``fixed``:
    R = radius_km_tail / radius_km_all."""

    placement: Literal["uniform", "kernel"] = "uniform"
    """How one shift is drawn among the admissible ones. ``uniform`` (default):
    every admissible shift is equally likely. ``kernel``: an isotropic
    zero-centred Gaussian in km of width ``kernel_sigma_fraction`` x R, which
    prefers small shifts (needs a radius)."""

    climatology: Literal["multiplier", "tolerance", "off"] = "multiplier"
    """What the climatology ``C(y, x)`` does. ``multiplier`` (default): the
    shifted field is multiplied by ``C(y, x) / C(y - dy, x - dx)``, so the
    storm takes on the climatological pattern of where it lands; no shift is
    rejected. ``tolerance``: a shift is admissible only if the storm's anchor
    lands where ``|ln C(anchor + shift) - ln C(anchor)| <=
    climatology_tolerance`` (the earlier hard constraint). ``off``: the
    climatology is not used."""

    radius_factor_tail: float = 0.5
    """Footprint mode: radius of a tail token as a fraction of its footprint radius."""

    radius_factor_all: float = 0.2
    """Footprint mode: radius of an ordinary token (mode ``all``)."""

    footprint_fraction: float = 0.5
    """Footprint = cells with accumulation >= this fraction of the storm's maximum
    cell accumulation (0.5 = the half-maximum footprint)."""

    radius_min_km: float = 20.0
    """Lower bound of a tail token's radius (footprint mode)."""

    radius_min_km_all: float = 20.0
    """Lower bound of an ordinary token's radius (footprint mode, mode ``all``).
    A radius below the cell size admits no shift, so keep it above one cell
    (about 11 km on a 0.1-degree grid)."""

    radius_max_km: float = 100.0
    """Upper bound of any radius (footprint mode)."""

    radius_km_tail: float = 50.0
    """Fixed mode: radius of a tail token (km)."""

    radius_km_all: float = 20.0
    """Fixed mode: radius of an ordinary token in mode ``all`` (km)."""

    coords: Literal["degrees", "km"] = "degrees"
    """Units of the grid coordinates: ``degrees`` (latitude/longitude; cell sizes
    converted with 111.32 km per degree, times cos(latitude) east-west) or ``km``."""

    min_retained_volume: float = 0.85
    """One number, two sides: at least this fraction of the storm's
    accumulation must stay inside the domain, and at most ``1 - this`` of the
    accumulation of the field after the shift may come from the fill of the
    vacated strip (mirrored or edge content; a dry fill adds nothing). The
    second side keeps a compact storm from being shifted so far that its own
    mirror image fills a wide strip. With ``radius_mode: domain`` this is the
    only constraint on the shift."""

    climatology_tolerance: float = float(np.log(1.3))
    """``climatology: tolerance`` only: maximum |ln C(anchor + shift) -
    ln C(anchor)|; log(1.3) = within 30%."""

    multiplier_bound: Optional[float] = None
    """``climatology: multiplier`` only: clip the multiplier ``C(dest)/C(source)``
    to ``[1/bound, bound]``. ``None`` (default) leaves it unbounded; on a
    3-degree domain it stays within 1.5, on a 9-degree domain with a
    sevenfold climatology range it reaches 7, which imprints the climatology
    on a moved storm. A bound of 2 would make it the third factor-of-two rule
    beside the intensity factor and the area change."""

    climatology_smoothing: float = 2.0
    """Gaussian smoothing (cells) applied to ``C`` before taking the log; 0 = none."""

    anchor: Literal["centroid", "footprint"] = "centroid"
    """``climatology: tolerance`` only. ``centroid``: evaluate ``ln C`` at the
    storm's volume-weighted centroid cell. ``footprint``: compare the
    accumulation-weighted mean of ``ln C`` under the shifted and the original
    footprint."""

    kernel_sigma_fraction: float = 0.5
    """``placement: kernel`` only: width of the zero-centred Gaussian kernel as
    a fraction of the radius."""

    climatology_floor_fraction: float = 0.01
    """``C`` is floored at this fraction of its maximum before the log."""

    fill: Literal["zero", "reflect", "edge"] = "reflect"
    """What enters the strip a shift vacates: ``zero`` (dry), ``reflect`` (the
    storm's own field mirrored across the new edge) or ``edge`` (the boundary
    row or column repeated across the strip). ``zero`` makes the record drier
    and puts a spurious edge into the spatial statistics; ``reflect`` copies
    the storm's interior outward, which for domain-filling storms is wetter
    than the strip that left; ``edge`` sits between the two."""


@dataclass
class ClimatologyMask:
    log_c: np.ndarray
    """``ln C`` on the (y, x) grid."""
    source: str
    smoothing: float
    n_fields: int
    cell_km: tuple[float, float] = (1.0, 1.0)
    """(north-south, east-west) size of one grid cell in km."""

    @property
    def shape(self) -> tuple[int, int]:
        return tuple(self.log_c.shape)  # type: ignore[return-value]

    def summary(self) -> dict:
        c = np.exp(self.log_c)
        return {"source": self.source, "smoothing_cells": float(self.smoothing),
                "n_fields": int(self.n_fields), "shape": list(self.shape),
                "cell_km": [round(float(self.cell_km[0]), 3), round(float(self.cell_km[1]), 3)],
                "max_over_min": float(c.max() / c.min()) if c.min() > 0 else None}

    def multiplier(self, dy: int, dx: int, symmetry: str = "identity",
                   bound: Optional[float] = None) -> np.ndarray:
        """``C(destination) / C(source)`` on the grid for a field that was put
        through ``symmetry`` and then shifted by ``(dy, dx)``: what the moved
        field is multiplied by so that it carries the climatological pattern
        of where it now sits instead of where it came from. The source cell of
        the filled strip lies outside the domain; it takes the nearest edge
        value of ``ln C``, so the strip is adjusted by the gradient across the
        edge only. The identity with zero shift gives ones."""
        if dy == 0 and dx == 0 and symmetry == "identity":
            return np.ones(self.shape)
        from .augment import apply_symmetry_2d
        src = shift_2d(apply_symmetry_2d(self.log_c, symmetry), int(dy), int(dx), mode="edge")
        m = np.exp(self.log_c - src)
        if bound is not None and bound > 1.0:
            m = np.clip(m, 1.0 / float(bound), float(bound))
        return m


def shift_2d(a: np.ndarray, dy: int, dx: int, mode: str = "edge") -> np.ndarray:
    """Shift a 2-D array by whole cells with the convention of
    :func:`shift_field` (``out[y, x] = a[y - dy, x - dx]``), the vacated strip
    filled by ``np.pad`` mode ``mode`` (``edge``, ``reflect``, ``constant`` =
    zeros)."""
    if dy == 0 and dx == 0:
        return a
    ny, nx = a.shape
    pad_y = (max(0, dy), max(0, -dy))
    pad_x = (max(0, dx), max(0, -dx))
    padded = np.pad(a, (pad_y, pad_x), mode=mode)
    y0 = pad_y[0] - dy
    x0 = pad_x[0] - dx
    return np.ascontiguousarray(padded[y0:y0 + ny, x0:x0 + nx])


def _smooth(field: np.ndarray, sigma: float) -> np.ndarray:
    if sigma and sigma > 0:
        from scipy.ndimage import gaussian_filter
        return gaussian_filter(field, sigma=sigma, mode="nearest")
    return field


KM_PER_DEGREE = 111.32


def grid_cell_km(da, coords: str = "degrees") -> tuple[float, float]:
    """(north-south, east-west) cell size in km of a (.., y, x) field."""
    y = np.asarray(da["y"].values, dtype=float)
    x = np.asarray(da["x"].values, dtype=float)
    dy = float(np.abs(np.diff(y)).mean()) if y.size > 1 else 1.0
    dx = float(np.abs(np.diff(x)).mean()) if x.size > 1 else 1.0
    if coords == "km":
        return dy, dx
    if coords != "degrees":
        raise ValidationError(f"unknown coords {coords!r}; use 'degrees' or 'km'")
    lat = float(np.deg2rad(y.mean()))
    return dy * KM_PER_DEGREE, dx * KM_PER_DEGREE * float(np.cos(lat))


def _log_mask(c: np.ndarray, smoothing: float, floor_fraction: float, source: str,
              n_fields: int, cell_km: tuple[float, float] = (1.0, 1.0)) -> ClimatologyMask:
    c = np.nan_to_num(np.asarray(c, dtype=float), nan=0.0)
    c = _smooth(c, smoothing)
    cmax = float(c.max())
    if not np.isfinite(cmax) or cmax <= 0:
        raise ValidationError("Climatology field is empty (all zero); cannot build a mask")
    c = np.clip(c, floor_fraction * cmax, None)
    return ClimatologyMask(log_c=np.log(c), source=source, smoothing=float(smoothing),
                           n_fields=n_fields, cell_km=(float(cell_km[0]), float(cell_km[1])))


def build_climatology_mask_from_record(
    record: xr.DataArray, config: TranspositionConfig | None = None,
) -> ClimatologyMask:
    """``C`` = per-cell mean hourly rate of the observed record (NaN skipped)."""
    cfg = config or TranspositionConfig()
    c = record.mean(dim="time", skipna=True).values
    return _log_mask(c, cfg.climatology_smoothing, cfg.climatology_floor_fraction,
                     "record_mean", int(record.sizes["time"]), grid_cell_km(record, cfg.coords))


def build_climatology_mask_from_events(
    event_paths: dict[int, str], event_ids, config: TranspositionConfig | None = None,
) -> ClimatologyMask:
    """``C`` = mean accumulation footprint of the given stored events (e.g. the tail set)."""
    cfg = config or TranspositionConfig()
    acc = None
    n = 0
    for eid in event_ids:
        ds = xr.open_zarr(event_paths[int(eid)], consolidated=False)
        da = ds[list(ds.data_vars)[0]].load()
        f = np.nan_to_num(da.values.astype(float), nan=0.0).sum(axis=0)
        acc = f if acc is None else acc + f
        n += 1
    if acc is None or n == 0:
        raise ValidationError("No events given for the climatology mask")
    return _log_mask(acc / n, cfg.climatology_smoothing, cfg.climatology_floor_fraction,
                     "event_footprints", n, grid_cell_km(da, cfg.coords))


def footprint(da: xr.DataArray | np.ndarray) -> np.ndarray:
    """Accumulation (sum over time) of a (time, y, x) field, missing hours dry."""
    v = da.values if hasattr(da, "values") else np.asarray(da)
    return np.nan_to_num(v.astype(float), nan=0.0).sum(axis=0)


def footprint_centroid(acc: np.ndarray) -> tuple[float, float] | None:
    """Accumulation-weighted centroid (row, col) in cell units, or None if dry."""
    tot = float(acc.sum())
    if tot <= 0:
        return None
    yy, xx = np.indices(acc.shape)
    return float((yy * acc).sum() / tot), float((xx * acc).sum() / tot)


def _retained_fraction(acc: np.ndarray, dy: int, dx: int) -> float:
    """Fraction of ``acc`` that stays inside the grid after the shift."""
    ny, nx = acc.shape
    tot = float(acc.sum())
    if tot <= 0:
        return 1.0
    y0, y1 = max(0, -dy), ny - max(0, dy)
    x0, x1 = max(0, -dx), nx - max(0, dx)
    if y1 <= y0 or x1 <= x0:
        return 0.0
    return float(acc[y0:y1, x0:x1].sum() / tot)


def _footprint_logc(acc: np.ndarray, log_c: np.ndarray, dy: int, dx: int) -> float:
    """Accumulation-weighted mean of ``ln C`` under the footprint shifted by (dy, dx)."""
    ny, nx = acc.shape
    y0, y1 = max(0, -dy), ny - max(0, dy)
    x0, x1 = max(0, -dx), nx - max(0, dx)
    if y1 <= y0 or x1 <= x0:
        return float("nan")
    a = acc[y0:y1, x0:x1]
    tot = float(a.sum())
    if tot <= 0:
        return float("nan")
    lc = log_c[y0 + dy:y1 + dy, x0 + dx:x1 + dx]
    return float((a * lc).sum() / tot)


def footprint_radius_km(acc: np.ndarray, cell_km: tuple[float, float],
                        fraction: float = 0.5) -> float:
    """Equivalent radius sqrt(A / pi), in km, of the cells whose accumulation is at
    least ``fraction`` of the storm's maximum cell accumulation."""
    amax = float(acc.max()) if acc.size else 0.0
    if amax <= 0:
        return 0.0
    area = float((acc >= fraction * amax).sum()) * cell_km[0] * cell_km[1]
    return float(np.sqrt(area / np.pi))


def domain_diagonal_km(shape: tuple[int, int], cell_km: tuple[float, float]) -> float:
    """Length of the domain diagonal in km: the radius that admits every shift."""
    return float(np.hypot(shape[0] * cell_km[0], shape[1] * cell_km[1]))


def shift_radius_km(acc: np.ndarray, cell_km: tuple[float, float], config: TranspositionConfig,
                    tail: bool) -> tuple[float, float]:
    """(radius, footprint radius) in km for one storm. In ``domain`` mode the
    radius is the domain diagonal, so that every shift is a candidate."""
    fp = footprint_radius_km(acc, cell_km, config.footprint_fraction)
    if config.radius_mode == "domain":
        return domain_diagonal_km(acc.shape, cell_km), fp
    if config.radius_mode == "fixed":
        return (config.radius_km_tail if tail else config.radius_km_all), fp
    if config.radius_mode != "footprint":
        raise ValidationError(f"unknown radius_mode {config.radius_mode!r}")
    f = config.radius_factor_tail if tail else config.radius_factor_all
    lo = config.radius_min_km if tail else config.radius_min_km_all
    return float(np.clip(f * fp, lo, config.radius_max_km)), fp


def _retained_table(acc: np.ndarray, DY: np.ndarray, DX: np.ndarray) -> np.ndarray:
    """Retained fraction for every shift of the grids ``DY``, ``DX`` at once
    (integral image), equal to :func:`_retained_fraction` shift by shift."""
    ny, nx = acc.shape
    tot = float(acc.sum())
    if tot <= 0:
        return np.ones(DY.shape)
    S = np.zeros((ny + 1, nx + 1))
    S[1:, 1:] = acc.cumsum(axis=0).cumsum(axis=1)
    y0 = np.maximum(0, -DY); y1 = ny - np.maximum(0, DY)
    x0 = np.maximum(0, -DX); x1 = nx - np.maximum(0, DX)
    ok = (y1 > y0) & (x1 > x0)
    y0c, y1c = np.clip(y0, 0, ny), np.clip(y1, 0, ny)
    x0c, x1c = np.clip(x0, 0, nx), np.clip(x1, 0, nx)
    kept = S[y1c, x1c] - S[y0c, x1c] - S[y1c, x0c] + S[y0c, x0c]
    return np.where(ok, kept / tot, 0.0)


def _rect_table(S: np.ndarray, y0, y1, x0, x1) -> np.ndarray:
    """Sums of ``acc`` over the rectangles ``[y0, y1) x [x0, x1)`` given as
    arrays, from the integral image ``S`` (zero for empty rectangles)."""
    ny, nx = S.shape[0] - 1, S.shape[1] - 1
    y0c, y1c = np.clip(y0, 0, ny), np.clip(y1, 0, ny)
    x0c, x1c = np.clip(x0, 0, nx), np.clip(x1, 0, nx)
    ok = (y1c > y0c) & (x1c > x0c)
    v = S[y1c, x1c] - S[y0c, x1c] - S[y1c, x0c] + S[y0c, x0c]
    return np.where(ok, v, 0.0)


def _fill_volume_table(acc: np.ndarray, DY: np.ndarray, DX: np.ndarray, fill: str) -> np.ndarray:
    """Accumulation that the fill of the vacated strip adds to the field for
    every shift of the grids ``DY``, ``DX`` (:func:`shift_field` semantics):
    zero for a dry fill; for ``reflect`` the mirror of the storm's own rows
    ``1..|dy|`` and columns ``1..|dx|`` next to the new edge (three rectangle
    sums of the original field: row strip, column strip, corner); for ``edge``
    the boundary row and column repeated."""
    ny, nx = acc.shape
    if fill == "zero":
        return np.zeros(DY.shape)
    S = np.zeros((ny + 1, nx + 1))
    S[1:, 1:] = acc.cumsum(axis=0).cumsum(axis=1)
    ady, adx = np.abs(DY), np.abs(DX)
    # the retained window of the original field
    ky0, ky1 = np.maximum(0, -DY), ny - np.maximum(0, DY)
    kx0, kx1 = np.maximum(0, -DX), nx - np.maximum(0, DX)
    if fill == "reflect":
        # mirrored source rows: [1, dy+1) for dy > 0, [ny-1-|dy|, ny-1) for dy < 0, empty for 0
        ry0 = np.where(DY > 0, 1, ny - 1 - ady); ry1 = np.where(DY > 0, ady + 1, ny - 1)
        cx0 = np.where(DX > 0, 1, nx - 1 - adx); cx1 = np.where(DX > 0, adx + 1, nx - 1)
        ry0, ry1 = np.where(DY == 0, 0, ry0), np.where(DY == 0, 0, ry1)
        cx0, cx1 = np.where(DX == 0, 0, cx0), np.where(DX == 0, 0, cx1)
        t1 = _rect_table(S, ry0, ry1, kx0, kx1)      # row strip over the retained columns
        t2 = _rect_table(S, ky0, ky1, cx0, cx1)      # column strip over the retained rows
        t3 = _rect_table(S, ry0, ry1, cx0, cx1)      # corner
        return t1 + t2 + t3
    if fill == "edge":
        ey = np.where(DY > 0, 0, ny - 1)            # boundary row repeated into the strip
        ex = np.where(DX > 0, 0, nx - 1)
        row = _rect_table(S, ey, ey + 1, kx0, kx1)   # that row over the retained columns
        col = _rect_table(S, ky0, ky1, ex, ex + 1)
        corner = acc[np.clip(ey, 0, ny - 1), np.clip(ex, 0, nx - 1)]
        return ady * row + adx * col + ady * adx * corner
    raise ValidationError(f"unknown fill mode {fill!r}; use 'zero', 'reflect' or 'edge'")


def _footprint_logc_table(acc: np.ndarray, log_c: np.ndarray, DY: np.ndarray, DX: np.ndarray,
                          retained: np.ndarray) -> np.ndarray:
    """Accumulation-weighted mean of ``ln C`` under the footprint shifted by
    every ``(DY, DX)`` (NaN where nothing of the storm stays inside), equal to
    :func:`_footprint_logc` shift by shift."""
    from scipy.signal import correlate2d
    ny, nx = acc.shape
    tot = float(acc.sum())
    # full cross-correlation: num[(ny-1) + dy, (nx-1) + dx] = sum_yx acc[y, x] * log_c[y + dy, x + dx]
    num = correlate2d(log_c, acc, mode="full")
    iy = np.clip(DY + (ny - 1), 0, 2 * ny - 2)
    ix = np.clip(DX + (nx - 1), 0, 2 * nx - 2)
    inside_box = (np.abs(DY) < ny) & (np.abs(DX) < nx)
    with np.errstate(invalid="ignore", divide="ignore"):
        v = num[iy, ix] / (retained * tot)
    return np.where(inside_box & (retained > 0), v, np.nan)


def candidate_shifts(acc: np.ndarray, mask: ClimatologyMask, radius_km: float,
                     config: TranspositionConfig) -> list[dict]:
    """Every integer cell shift whose length in km is within the radius, with its
    constraint values and verdict (``allowed``). The zero shift is always
    allowed. Computed for all shifts at once."""
    if mask.shape != acc.shape:
        raise ValidationError(f"Mask shape {mask.shape} != field shape {acc.shape}")
    ny, nx = acc.shape
    ky, kx = mask.cell_km
    cen = footprint_centroid(acc)
    if cen is None:
        return [{"dy": 0, "dx": 0, "km": 0.0, "retained": 1.0, "fabricated": 0.0, "dlogc": 0.0,
                 "allowed": True}]
    cy, cx = int(round(cen[0])), int(round(cen[1]))
    cy = min(max(cy, 0), ny - 1)
    cx = min(max(cx, 0), nx - 1)
    my = int(np.floor(radius_km / ky + 1e-9)); mx = int(np.floor(radius_km / kx + 1e-9))
    my, mx = min(my, ny), min(mx, nx)            # beyond the domain nothing is retained
    DY, DX = np.meshgrid(np.arange(-my, my + 1), np.arange(-mx, mx + 1), indexing="ij")
    KM = np.hypot(DY * ky, DX * kx)
    in_radius = KM <= radius_km + 1e-9
    retained = _retained_table(acc, DY, DX)
    AY, AX = cy + DY, cx + DX
    inside = (AY >= 0) & (AY < ny) & (AX >= 0) & (AX < nx)
    # change of ln C at the anchor: enforced in mode 'tolerance', reported otherwise
    if config.anchor == "footprint":
        base = _footprint_logc(acc, mask.log_c, 0, 0)
        v = _footprint_logc_table(acc, mask.log_c, DY, DX, retained)
        dlogc = np.where(np.isfinite(v), v - base, np.inf)
    elif config.anchor == "centroid":
        lc = mask.log_c[np.clip(AY, 0, ny - 1), np.clip(AX, 0, nx - 1)]
        dlogc = np.where(inside, lc - mask.log_c[cy, cx], np.inf)
    else:
        raise ValidationError(f"unknown anchor {config.anchor!r}; use 'centroid' or 'footprint'")
    if config.climatology == "tolerance":
        clim_ok = np.abs(dlogc) <= config.climatology_tolerance
    elif config.climatology in ("multiplier", "off"):
        clim_ok = np.ones(DY.shape, dtype=bool)
    else:
        raise ValidationError(f"unknown climatology {config.climatology!r}; use 'multiplier', "
                              "'tolerance' or 'off'")
    # the fill side of the same number: share of the final accumulation that the
    # fill of the vacated strip would contribute
    tot = float(acc.sum())
    fill_vol = _fill_volume_table(acc, DY, DX, config.fill)
    with np.errstate(invalid="ignore", divide="ignore"):
        fabricated = np.where(retained * tot + fill_vol > 0,
                              fill_vol / (retained * tot + fill_vol), 0.0)
    allowed = ((DY == 0) & (DX == 0)) | (
        inside & clim_ok & (retained >= config.min_retained_volume)
        & (fabricated <= 1.0 - config.min_retained_volume + 1e-12))
    allowed &= in_radius
    sel = np.where(in_radius)
    rows: list[dict] = []
    for i, j in zip(*sel):
        rows.append({"dy": int(DY[i, j]), "dx": int(DX[i, j]), "km": float(KM[i, j]),
                     "retained": float(retained[i, j]), "fabricated": float(fabricated[i, j]),
                     "dlogc": float(dlogc[i, j]), "allowed": bool(allowed[i, j])})
    return rows


def sample_shift(acc: np.ndarray, mask: ClimatologyMask, radius_km: float,
                 rng: np.random.Generator, config: TranspositionConfig) -> tuple[int, int, dict]:
    """Draw one admissible shift: uniformly (default) or with a zero-centred
    Gaussian kernel in km (``placement: kernel``). ``shift_reach_km`` in the
    record is the longest admissible shift of this storm."""
    if radius_km <= 0:
        return 0, 0, {"shift_dy": 0, "shift_dx": 0, "shift_km": 0.0, "shift_n_allowed": 1,
                      "shift_retained": 1.0, "shift_fabricated": 0.0, "shift_dlogc": 0.0,
                      "shift_radius_km": 0.0, "shift_reach_km": 0.0,
                      "shift_placement": config.placement}
    cands = [c for c in candidate_shifts(acc, mask, radius_km, config) if c["allowed"]]
    if config.placement == "kernel":
        sigma = max(config.kernel_sigma_fraction * radius_km, 1e-6)
        w = np.array([np.exp(-c["km"] ** 2 / (2.0 * sigma ** 2)) for c in cands])
    elif config.placement == "uniform":
        w = np.ones(len(cands))
    else:
        raise ValidationError(f"unknown placement {config.placement!r}; use 'uniform' or 'kernel'")
    p = w / w.sum()
    j = int(rng.choice(len(cands), p=p))
    c = cands[j]
    return int(c["dy"]), int(c["dx"]), {
        "shift_dy": int(c["dy"]), "shift_dx": int(c["dx"]), "shift_km": float(c["km"]),
        "shift_n_allowed": int(len(cands)), "shift_retained": float(c["retained"]),
        "shift_fabricated": float(c["fabricated"]),
        "shift_dlogc": float(c["dlogc"]), "shift_radius_km": float(radius_km),
        "shift_reach_km": float(max(q["km"] for q in cands)),
        "shift_placement": config.placement,
    }


def shift_field(da: xr.DataArray, dy: int, dx: int, fill: str = "zero") -> xr.DataArray:
    """Shift a (time, y, x) field by whole cells.

    ``dy = +1`` moves the content one row towards higher ``y`` index, ``dx = +1``
    one column towards higher ``x`` index. Coordinates are kept, so the grid
    does not move: the storm does. The vacated strip is dry (``fill="zero"``)
    or the field mirrored across the new edge (``fill="reflect"``); what leaves
    the domain is dropped either way.
    """
    if dy == 0 and dx == 0:
        return da
    v = da.values
    nt, ny, nx = v.shape
    if fill in ("reflect", "edge"):
        pad_y = (max(0, dy), max(0, -dy))
        pad_x = (max(0, dx), max(0, -dx))
        padded = np.pad(v, ((0, 0), pad_y, pad_x), mode=fill)
        y0 = pad_y[0] - dy
        x0 = pad_x[0] - dx
        out = padded[:, y0:y0 + ny, x0:x0 + nx]
        return da.copy(data=np.ascontiguousarray(out))
    if fill != "zero":
        raise ValidationError(f"unknown fill mode {fill!r}; use 'zero', 'reflect' or 'edge'")
    out = np.zeros_like(v)
    y0, y1 = max(0, -dy), ny - max(0, dy)
    x0, x1 = max(0, -dx), nx - max(0, dx)
    if y1 > y0 and x1 > x0:
        out[:, y0 + dy:y1 + dy, x0 + dx:x1 + dx] = v[:, y0:y1, x0:x1]
    return da.copy(data=out)


def cell_spacing(da: xr.DataArray) -> tuple[float, float]:
    """Signed (dy, dx) coordinate step per index step, in coordinate units.

    Negative when the coordinate decreases with the index (a north-up latitude
    axis), so that ``shift_dy * dy`` is the displacement in coordinate units.
    """
    def _sp(c):
        c = np.asarray(c, dtype=float)
        return float(c[1] - c[0]) if c.size > 1 else float("nan")
    return _sp(da["y"].values), _sp(da["x"].values)
