"""Instantiate a single event: load, stretch time, scale intensity."""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np
import xarray as xr

from ..events.features import PEAK_WINDOW_HOURS, peak_areal_accumulation
from ..exceptions import ValidationError
from .augment import apply_symmetry, warp_field
from .transpose import _retained_fraction, footprint, footprint_centroid, shift_field


def _load_event_slice(
    event_id: int,
    event_paths: dict[int, str],
) -> xr.DataArray:
    """Load a historical event slice from Zarr."""
    if event_id not in event_paths:
        raise ValidationError(
            f"Event ID {event_id} not found in event store. "
            f"Available: {sorted(event_paths.keys())[:10]}..."
        )
    path = event_paths[event_id]
    if not Path(path).exists():
        raise ValidationError(f"Event store path does not exist: {path}")

    ds = xr.open_zarr(path, consolidated=False)
    # Take the first (and typically only) data variable
    var = list(ds.data_vars)[0]
    return ds[var].load()


def _temporal_resample(
    da: xr.DataArray,
    target_hours: int,
) -> xr.DataArray:
    """Stretch or compress an event slice to *target_hours* timesteps.

    Uses nearest-neighbour resampling along the time axis: each target
    timestep picks the source frame at the proportionally equivalent
    position.
    """
    src_hours = da.sizes["time"]
    if src_hours == target_hours:
        return da

    # Map each target index to a source index (nearest-neighbour)
    src_indices = np.round(
        np.linspace(0, src_hours - 1, target_hours)
    ).astype(int)

    resampled = da.isel(time=src_indices)
    # Build new time coordinate (placeholder; will be overwritten in stitch)
    new_times = np.arange(target_hours, dtype="timedelta64[1h]") + da["time"].values[0]
    resampled = resampled.assign_coords(time=new_times)
    return resampled


def _temporal_resample_daily(
    da: xr.DataArray,
    target_hours: int,
    phase_hours: int = 0,
) -> xr.DataArray:
    """Stretch or compress a multi-day event to *target_hours* while keeping its
    diurnal cycle on the clock and its peak day in the result.

    Hourly nearest-neighbour resampling of a 300-hour storm by a factor 0.7
    turns its internal 24-hour cycle into a 17-hour one, which smears the
    diurnal cycle of the synthetic record. Here the mapping is done on whole
    days: target day ``j_d`` takes source day ``round(j_d (n_src-1)/(n_tgt-1))``
    (nearest-neighbour on days, so no day is favoured), the source day of
    largest 24-hour domain-mean accumulation (the peak day) is forced in when
    compression would have skipped it, and within a day the hour of day is
    kept, offset by ``phase_hours`` so that a
    frame observed at clock hour ``h`` lands at clock hour ``h`` again
    (``phase_hours`` = token start hour minus source start hour, mod 24). An
    index that falls past the source's last frame steps back one day. Events
    shorter than a day on either side fall back to the hourly mapping.
    """
    src_hours = da.sizes["time"]
    if src_hours < 24 or target_hours < 24:
        return _temporal_resample(da, target_hours)
    if src_hours == target_hours and int(phase_hours) % 24 == 0:
        return da
    n_src = int(np.ceil(src_hours / 24))
    n_tgt = int(np.ceil(target_hours / 24))
    dm = np.nan_to_num(da.values.astype(float), nan=0.0).mean(axis=(1, 2))
    day_sum = np.array([dm[24 * d:24 * d + 24].sum() for d in range(n_src)])
    p_s = int(np.argmax(day_sum))
    if n_tgt == 1:
        src_day_of = np.array([p_s])
    else:
        # uniform nearest-neighbour mapping of days (no day is favoured), with
        # the peak day forced in if compression would have skipped it
        src_day_of = np.round(np.arange(n_tgt) * (n_src - 1) / (n_tgt - 1)).astype(int)
        if p_s not in src_day_of:
            src_day_of[int(np.argmin(np.abs(src_day_of - p_s)))] = p_s
    j = np.arange(target_hours)
    src_day = src_day_of[j // 24]
    hour = (j + int(phase_hours)) % 24
    idx = src_day * 24 + hour
    while np.any(idx >= src_hours):
        idx = np.where(idx >= src_hours, idx - 24, idx)
    idx = np.clip(idx, 0, src_hours - 1)
    resampled = da.isel(time=idx)
    new_times = np.arange(target_hours, dtype="timedelta64[1h]") + da["time"].values[0]
    return resampled.assign_coords(time=new_times)


def _intensity_scale(
    da: xr.DataArray,
    target_mean: float | None,
    max_scale: float | None = 5.0,
) -> xr.DataArray:
    """Scale intensity so that the spatial-domain mean matches *target_mean*.

    Preserves the relative spatial pattern. If *target_mean* is None or
    the source mean is zero, returns the data unchanged.

    The multiplicative factor is clipped to ``[1/max_scale, max_scale]`` to
    avoid pathological amplification (or collapse) when a token's target mean
    is far from the matched analog's own mean — the unbounded version is the
    main driver of an over-heavy synthetic volume tail. Set *max_scale* to
    ``None`` to disable clipping.
    """
    if target_mean is None:
        return da

    src_mean = float(da.mean())
    if src_mean <= 0:
        return da

    factor = target_mean / src_mean
    if max_scale is not None and max_scale > 0:
        factor = float(np.clip(factor, 1.0 / max_scale, max_scale))
    scaled = da * factor
    return scaled.clip(min=0)


def instantiate_event_with_transform(
    event_id: int,
    event_paths: dict[int, str],
    target_duration: int | None = None,
    target_mean_intensity: float | None = None,
    max_intensity_scale: float | None = 5.0,
    *,
    shift: tuple[int, int] | None = None,
    shift_sampler: Callable[[np.ndarray], tuple[int, int, dict]] | None = None,
    shift_fill: str = "zero",
    shift_multiplier: Callable[[int, int], np.ndarray] | None = None,
    target_peak24: float | None = None,
    intensity_bounds: tuple[float, float] | None = None,
    day_preserving: bool = False,
    phase_hours: int = 0,
    drop_leading_hours: int = 0,
    symmetry: str | None = None,
    warp: tuple[np.ndarray, np.ndarray] | None = None,
) -> tuple[xr.DataArray, dict]:
    """Instantiate an event and report the transform that was actually applied.

    The transform is applied in a fixed order: temporal resampling, then the
    optional grid symmetry and smooth deformation (``augment.py``), then the
    optional whole-field shift (stochastic transposition) with its climatology
    multiplier, then the coherent intensity factor. The geometry comes before
    the factor because a shift drops the part of the storm that leaves the
    domain, and the factor is what then restores the requested magnitude.

    Keyword-only extensions (all optional, defaults reproduce the plain path):

    ``shift``
        Fixed ``(dy, dx)`` cell shift applied to every hour.
    ``shift_sampler``
        Callable receiving the accumulation footprint of the time-resampled
        field and returning ``(dy, dx, info)``; used when ``shift`` is None.
    ``target_peak24``
        Rescale so that the field's peak 24-hour areal accumulation equals this
        value (the tail magnitude ``M``) instead of matching the mean intensity.
        Takes precedence over ``target_mean_intensity``.
    ``intensity_bounds``
        Explicit ``(lo, hi)`` bounds of the factor, overriding the symmetric
        ``[1/max_intensity_scale, max_intensity_scale]`` bound.
    ``shift_fill``
        ``zero`` (dry strip) or ``reflect`` (field mirrored across the new edge).
    ``shift_multiplier``
        Callable ``(dy, dx) -> (y, x) array`` applied cell by cell to every hour
        after a non-zero shift (the climatology multiplier
        ``C(y, x) / C(y - dy, x - dx)``); the intensity factor comes after it.
    ``day_preserving`` / ``phase_hours``
        Resample multi-day events day by day, keeping the hour of day (shifted
        by ``phase_hours``), so the diurnal cycle inside a long storm stays on
        the clock; see :func:`_temporal_resample_daily`.
    ``drop_leading_hours``
        Drop this many frames from the start before anything else (used with
        ``target_duration=None`` to place a native-length analog so that its
        frames sit at the clock hours they were observed at).
    ``symmetry`` / ``warp``
        A grid symmetry name (``augment.SYMMETRIES``) and a displacement field
        ``(uy, ux)`` in cells, applied to every hour alike before the shift.
        The multiplier is applied whenever the symmetry or the shift moved
        the field.

    Same as :func:`instantiate_event`, but also returns a record of the
    *realized* transform, so a caller can audit how much the retrieved analog
    was altered rather than take the word "light" on trust. The record has:

    ``source_duration`` / ``target_duration`` / ``duration_ratio``
        Native length of the analog, requested length, and their ratio (1.0
        when no temporal resampling happened).
    ``source_mean`` / ``target_mean``
        Domain mean of the analog *after* temporal resampling, and the mean the
        token asked for.
    ``alpha_raw`` / ``alpha`` / ``alpha_clipped``
        The unbounded intensity factor, the factor after the
        ``[1/max_scale, max_scale]`` clip, and whether the clip bound.
    ``identity``
        True when neither transform did anything (up to float tolerance) — the
        expected outcome of the default ``nearest`` rule with coupled
        attributes, where the analog *is* the event the attributes came from.

    Returns
    -------
    (xr.DataArray, dict)
    """
    da = _load_event_slice(event_id, event_paths)
    info: dict = {
        "event_id": int(event_id),
        "source_duration": int(da.sizes["time"]),
        "target_duration": None,
        "duration_ratio": 1.0,
        "source_mean": None,
        "target_mean": None,
        "alpha_raw": 1.0,
        "alpha": 1.0,
        "alpha_clipped": False,
        "rescale_on": None,
        "shift_dy": 0,
        "shift_dx": 0,
        "shift_retained": 1.0,
    }

    info["resample"] = None
    info["drop_leading_hours"] = 0
    if drop_leading_hours and drop_leading_hours > 0 and da.sizes["time"] > drop_leading_hours:
        da = da.isel(time=slice(int(drop_leading_hours), None))
        info["drop_leading_hours"] = int(drop_leading_hours)
        info["source_duration"] = int(da.sizes["time"])
    if target_duration is not None:
        info["target_duration"] = int(target_duration)
        info["duration_ratio"] = float(target_duration) / float(info["source_duration"])
        if day_preserving:
            da = _temporal_resample_daily(da, target_duration, phase_hours)
            info["resample"] = "daily"
            info["phase_hours"] = int(phase_hours) % 24
        else:
            da = _temporal_resample(da, target_duration)
            info["resample"] = "hourly"

    # ── grid symmetry and smooth deformation (geometric variants) ────────
    moved = False
    if symmetry is not None:
        info["symmetry"] = str(symmetry)
        if symmetry != "identity":
            da = da.copy(data=apply_symmetry(da.values, str(symmetry)))
            moved = True
    if warp is not None:
        uy, ux = np.asarray(warp[0], float), np.asarray(warp[1], float)
        if np.any(uy) or np.any(ux):
            da = da.copy(data=warp_field(da.values, uy, ux))
            info["warped"] = True

    # ── whole-field shift (stochastic transposition) ─────────────────────
    if shift is None and shift_sampler is not None:
        dy, dx, sinfo = shift_sampler(footprint(da))
        info.update(sinfo)
        shift = (int(dy), int(dx))
    shifted = shift is not None and (shift[0] != 0 or shift[1] != 0)
    if shifted or (moved and shift_multiplier is not None):
        before = float(footprint(da).sum())
        dy, dx = (int(shift[0]), int(shift[1])) if shifted else (0, 0)
        kept = _retained_fraction(footprint(da), dy, dx)
        if shifted:
            da = shift_field(da, dy, dx, fill=shift_fill)
        if shift_multiplier is not None:
            m = np.asarray(shift_multiplier(dy, dx), dtype=float)
            if m.shape != tuple(da.shape[1:]):
                raise ValidationError(f"shift multiplier shape {m.shape} != field {da.shape[1:]}")
            da = da.copy(data=(da.values * m[None, :, :]).astype(da.dtype, copy=False))
            info["shift_multiplier_min"] = float(m.min())
            info["shift_multiplier_max"] = float(m.max())
        after = float(footprint(da).sum())
        info["shift_dy"], info["shift_dx"] = dy, dx
        info.setdefault("shift_km", None)
        info["shift_retained"] = float(kept)          # share of the storm kept in the domain
        info["shift_volume_ratio"] = float(after / before) if before > 0 else 1.0
        info["shift_fill"] = shift_fill

    # ── coherent intensity factor ────────────────────────────────────────
    if intensity_bounds is not None:
        lo, hi = float(intensity_bounds[0]), float(intensity_bounds[1])
    elif max_intensity_scale is not None and max_intensity_scale > 0:
        lo, hi = 1.0 / float(max_intensity_scale), float(max_intensity_scale)
    else:
        lo, hi = None, None

    def _clip(raw: float) -> float:
        return float(np.clip(raw, lo, hi)) if lo is not None else float(raw)

    if target_peak24 is not None and np.isfinite(target_peak24):
        # Tail tokens: match the magnitude M, so the tail magnitude distribution
        # of the catalog is what the synthetic record reproduces.
        src_peak = peak_areal_accumulation(
            np.nan_to_num(da.values.astype(float), nan=0.0).mean(axis=(1, 2)), PEAK_WINDOW_HOURS)
        info["rescale_on"] = "peak24_areal"
        info["source_peak24"] = float(src_peak)
        info["target_peak24"] = float(target_peak24)
        if src_peak > 0:
            raw = float(target_peak24) / src_peak
            alpha = _clip(raw)
            info["alpha_raw"] = raw
            info["alpha"] = alpha
            info["alpha_clipped"] = not np.isclose(raw, alpha, rtol=1e-12, atol=1e-12)
            da = (da * alpha).clip(min=0)
    elif target_mean_intensity is not None and np.isfinite(target_mean_intensity):
        src_mean = float(da.mean())
        info["rescale_on"] = "mean_intensity"
        info["source_mean"] = src_mean
        info["target_mean"] = float(target_mean_intensity)
        if src_mean > 0:
            raw = float(target_mean_intensity) / src_mean
            alpha = _clip(raw)
            info["alpha_raw"] = raw
            info["alpha"] = alpha
            info["alpha_clipped"] = not np.isclose(raw, alpha, rtol=1e-12, atol=1e-12)
            if intensity_bounds is None:
                da = _intensity_scale(da, target_mean_intensity, max_scale=max_intensity_scale)
            else:
                da = (da * alpha).clip(min=0)

    info["realized_duration"] = int(da.sizes["time"])
    cen = footprint_centroid(footprint(da))
    info["centroid_y"], info["centroid_x"] = (None, None) if cen is None else (
        float(cen[0]), float(cen[1]))

    # "Identity" tolerates ~1e-3 on alpha: the catalog's mean_intensity averages
    # hourly domain means while da.mean() averages the cube, so a self-match
    # lands on 1.0 only to within float/NaN-handling noise.
    info["identity"] = bool(
        abs(info["duration_ratio"] - 1.0) < 1e-12 and abs(info["alpha"] - 1.0) <= 1e-3
        and info["shift_dy"] == 0 and info["shift_dx"] == 0
        and (info.get("phase_hours", 0) % 24 == 0)
        and info.get("symmetry", "identity") == "identity" and not info.get("warped", False)
    )
    return da, info


def summarize_transforms(records: list[dict]) -> dict:
    """Aggregate :func:`instantiate_event_with_transform` records into statistics.

    Reported per run so that a claim about how much the analogs were altered is
    a measurement rather than an adjective.
    """
    if not records:
        return {"n_tokens": 0}
    a = np.asarray([r["alpha"] for r in records], float)
    r_ = np.asarray([r["duration_ratio"] for r in records], float)
    ident = np.asarray([r["identity"] for r in records], bool)
    clipped = np.asarray([r["alpha_clipped"] for r in records], bool)

    def q(v):
        return {"median": float(np.median(v)), "p05": float(np.percentile(v, 5)),
                "p95": float(np.percentile(v, 95)), "min": float(v.min()),
                "max": float(v.max())}

    return {
        "n_tokens": int(a.size),
        "alpha": q(a),
        "alpha_frac_within_1pct": float((np.abs(a - 1.0) <= 0.01).mean()),
        "alpha_frac_within_10pct": float((np.abs(a - 1.0) <= 0.10).mean()),
        "alpha_frac_clipped": float(clipped.mean()),
        "duration_ratio": q(r_),
        "duration_frac_unity": float(np.isclose(r_, 1.0, atol=1e-12).mean()),
        "frac_identity_transform": float(ident.mean()),
    }


def instantiate_event(
    event_id: int,
    event_paths: dict[int, str],
    target_duration: int | None = None,
    target_mean_intensity: float | None = None,
    max_intensity_scale: float | None = 5.0,
) -> xr.DataArray:
    """Load a historical event slice and transform it to match a target spec.

    Parameters
    ----------
    event_id : int
        Historical event ID to load.
    event_paths : dict[int, str]
        Mapping from event ID to Zarr path (from ``EventStore.event_paths``).
    target_duration : int, optional
        Desired number of hourly timesteps. If *None*, keep the original.
    target_mean_intensity : float, optional
        Desired mean precipitation rate. If *None*, keep the original.
    max_intensity_scale : float, optional
        Cap on the intensity rescaling factor (and its reciprocal). Prevents a
        single far-off target from inflating an event's volume into the tail.
        ``None`` disables the cap.

    Returns
    -------
    xr.DataArray
        Transformed event slice with dims ``(time, y, x)``.
    """
    da, _ = instantiate_event_with_transform(
        event_id, event_paths, target_duration, target_mean_intensity,
        max_intensity_scale,
    )
    return da
