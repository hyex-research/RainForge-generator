"""Design (beyond-record) areal storms from a pool of tail templates.

A design areal storm of return period ``T`` has a magnitude, the peaks-over-
threshold return level ``RL(T)`` estimated outside the generator, and a field.
Earlier the field was always the single largest observed storm, rescaled; here
it is drawn from the declustered tail pool, shifted (see ``transpose.py``), and
then coherently rescaled so that its peak 24-hour areal accumulation equals
``RL(T)``. Several templates give a design-storm set whose members come from
different observed storms at different positions, and the set reports how many
distinct sources it used.

Which eligible storms make up the set is decided by construction, not by
chance (``selection: farthest``): the first template is the largest eligible
storm, and each next one is the eligible storm least correlated (pattern
correlation of the peak 24-hour depth map) with those already chosen, so the
set is as dissimilar as the pool allows. When more templates are asked for
than storms are eligible, the order is repeated and the summary says how many
templates are repeats of a source.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
import xarray as xr

from ..events.features import PEAK_WINDOW_HOURS, peak_areal_accumulation, rolling_sum
from ..exceptions import ValidationError
from ..retrieval.tail import TailPool
from .augment import (
    AugmentationConfig, apply_symmetry, draw_symmetry, pool_geometry, sample_warp, warp_field,
)
from .diagnostics import effective_number
from .instantiate import _load_event_slice
from .transpose import (
    shift_radius_km,
    ClimatologyMask, TranspositionConfig, cell_spacing, footprint, footprint_centroid,
    grid_cell_km as cell_km_of, sample_shift,
)


@dataclass
class DesignStormConfig:
    n_templates: int = 20
    """Number of design fields to synthesize per return period."""

    max_scale: float = 2.0
    """A template must reach ``RL(T)`` with a coherent factor at most this large,
    i.e. its magnitude must be at least ``RL(T) / max_scale``."""

    min_templates: int = 3
    """If fewer eligible templates exist, the ``min_templates`` largest are used
    (and the summary says so: ``fallback_largest``)."""

    max_peak_cell_ratio: float | None = 1.0
    """A template is eligible only if, rescaled to the return level, its peak
    cell intensity stays within this ratio of the largest value any cell of
    the domain reached in the record (``obs_max_cell``). ``None`` disables the
    constraint. A shift that would breach it is rejected (template used
    unshifted)."""

    selection: Literal["farthest", "random"] = "farthest"
    """``farthest`` (default): deterministic farthest-point order of the
    eligible storms by pattern dissimilarity, starting from the largest.
    ``random``: without replacement while the pool lasts, then with (the
    earlier rule)."""

    seed: int = 0


def eligible_templates(pool: TailPool, return_level: float, cfg: DesignStormConfig,
                       obs_max_cell: float | None = None) -> tuple[pd.DataFrame, bool]:
    """Pool members that reach the return level with a coherent factor of at most
    ``max_scale`` and, when ``obs_max_cell`` is known, without any cell exceeding
    ``max_peak_cell_ratio`` times the largest observed cell value.

    Returns ``(eligible, fallback)``; ``fallback`` is True when fewer than
    ``min_templates`` qualified and the ``min_templates`` largest storms were
    taken instead.
    """
    col = pool.config.magnitude_column
    m = pool.members[col].to_numpy(dtype=float)
    factor = np.where(m > 0, return_level / np.where(m > 0, m, 1.0), np.inf)
    ok = factor <= cfg.max_scale
    if (obs_max_cell is not None and cfg.max_peak_cell_ratio is not None
            and "peak_intensity" in pool.members.columns):
        peak = pool.members["peak_intensity"].to_numpy(dtype=float)
        ok &= factor * peak <= cfg.max_peak_cell_ratio * float(obs_max_cell)
    elig = pool.members[ok]
    fallback = False
    if len(elig) < cfg.min_templates:
        elig = pool.members.sort_values(col, ascending=False).head(cfg.min_templates)
        fallback = True
    return elig.reset_index(drop=True), fallback


def peak_depth_map(da: xr.DataArray, window: int = PEAK_WINDOW_HOURS) -> np.ndarray:
    """Depth (mm) over the ``window`` hours of largest domain-mean accumulation
    (the whole event when shorter)."""
    v = np.nan_to_num(da.values.astype(float), nan=0.0)
    if v.shape[0] <= window:
        return v.sum(axis=0)
    i0 = int(np.argmax(rolling_sum(v.mean(axis=(1, 2)), window)))
    return v[i0:i0 + window].sum(axis=0)


def pattern_correlation_matrix(maps: list[np.ndarray]) -> np.ndarray:
    """Pearson correlation between every pair of maps (a constant map
    correlates zero with everything)."""
    X = np.array([m.ravel().astype(float) for m in maps])
    X = X - X.mean(axis=1, keepdims=True)
    sd = X.std(axis=1, keepdims=True)
    X = np.where(sd > 0, X / np.where(sd > 0, sd, 1.0), 0.0)
    return X @ X.T / X.shape[1]


def order_by_dissimilarity(maps: list[np.ndarray], start: int = 0) -> list[int]:
    """Farthest-point order of ``maps``: ``start`` first, then repeatedly the
    map whose smallest distance (1 - pattern correlation) to the maps already
    chosen is largest; ties go to the lower index, so the order is
    deterministic. Returns a permutation of ``range(len(maps))``."""
    n = len(maps)
    if n == 0:
        return []
    if not 0 <= start < n:
        raise ValidationError(f"start {start} outside 0..{n - 1}")
    D = 1.0 - pattern_correlation_matrix(maps)
    chosen = [int(start)]
    mind = D[start].copy()
    mind[start] = -np.inf
    while len(chosen) < n:
        nxt = int(np.argmax(mind))
        chosen.append(nxt)
        mind = np.minimum(mind, D[nxt])
        mind[nxt] = -np.inf
    return chosen


def choose_templates(elig: pd.DataFrame, n: int, rng: np.random.Generator) -> list[int]:
    """``n`` row positions: without replacement while the pool lasts, then with."""
    k = len(elig)
    if k == 0:
        raise ValidationError("No eligible design templates")
    if n <= k:
        return [int(i) for i in rng.choice(k, size=n, replace=False)]
    first = [int(i) for i in rng.permutation(k)]
    rest = [int(i) for i in rng.choice(k, size=n - k, replace=True)]
    return first + rest


def synthesize_design_storms(
    pool: TailPool,
    event_paths: dict[int, str],
    return_level: float,
    cfg: DesignStormConfig | None = None,
    transposition: TranspositionConfig | None = None,
    mask: ClimatologyMask | None = None,
    obs_max_cell: float | None = None,
    wet_threshold: float = 0.1,
    fields: list[xr.DataArray] | None = None,
    augmentation: AugmentationConfig | None = None,
) -> tuple[list[dict], list[np.ndarray], dict]:
    """Synthesize ``cfg.n_templates`` design fields at ``return_level``.

    Returns ``(records, depth_maps, summary)``: one record and one 24-hour
    depth map (over the peak window, mm) per template, plus a summary with the
    number of distinct sources, the effective number and the centroid spread.
    When a list is passed as ``fields`` the full hourly (time, y, x) field of
    every template, shifted and rescaled, is appended to it.
    """
    cfg = cfg or DesignStormConfig()
    tcfg = transposition or TranspositionConfig()
    if tcfg.mode != "off" and mask is None:
        raise ValidationError("Transposition needs a climatology mask")
    acfg = augmentation or AugmentationConfig(mode="off")
    geometry = None
    if acfg.mode != "off":
        cell_km = (tuple(mask.cell_km) if mask is not None
                   else cell_km_of(_load_event_slice(int(pool.members[pool.config.event_id_column].iloc[0]),
                                                     event_paths), tcfg.coords))
        geometry = pool_geometry(pool.members, event_paths, cell_km, acfg, pool.config.event_id_column)
    col = pool.config.magnitude_column
    elig, fallback = eligible_templates(pool, return_level, cfg, obs_max_cell)
    rng = np.random.default_rng([int(cfg.seed), 1])
    corr_stats: dict = {}
    if cfg.selection == "farthest":
        maps0 = [peak_depth_map(_load_event_slice(int(e), event_paths))
                 for e in elig[pool.config.event_id_column]]
        start = int(np.argmax(elig[col].to_numpy(dtype=float)))
        order = order_by_dissimilarity(maps0, start)
        picks = [order[i % len(order)] for i in range(cfg.n_templates)]
        distinct = order[:min(cfg.n_templates, len(order))]
        if len(distinct) > 1:
            C = pattern_correlation_matrix([maps0[i] for i in distinct])
            off = C[np.triu_indices(len(distinct), 1)]
            corr_stats = {"pattern_corr_max": float(off.max()),
                          "pattern_corr_median": float(np.median(off))}
    elif cfg.selection == "random":
        picks = choose_templates(elig, cfg.n_templates, rng)
    else:
        raise ValidationError(f"unknown selection {cfg.selection!r}; use 'farthest' or 'random'")
    peak_cap = (cfg.max_peak_cell_ratio * float(obs_max_cell)
                if (obs_max_cell is not None and cfg.max_peak_cell_ratio is not None) else None)

    records: list[dict] = []
    maps: list[np.ndarray] = []
    for i, pos in enumerate(picks):
        row = elig.iloc[pos]
        eid = int(row[pool.config.event_id_column])
        da = _load_event_slice(eid, event_paths)
        sp_y, sp_x = cell_spacing(da)
        rec = {"template_index": i, "event_id": eid,
               "start_time": str(pd.Timestamp(row[pool.config.start_time_column])),
               "duration_h": int(da.sizes["time"]), "magnitude": float(row[col]),
               "shift_dy": 0, "shift_dx": 0, "shift_retained": 1.0, "shift_n_allowed": 1}
        # geometric variant: symmetry and deformation before the shift
        sym_name = "identity"
        if geometry is not None:
            rng_a = np.random.default_rng([int(cfg.seed), i, 1299709])
            geom = geometry[geometry[pool.config.event_id_column] == eid].iloc[0].to_dict()
            sym_name, sinfo_a = draw_symmetry(geom, geometry, acfg, rng_a,
                                              tuple(mask.cell_km) if mask is not None else cell_km_of(da, tcfg.coords))
            rec.update(sinfo_a)
            if sym_name != "identity":
                da = da.copy(data=apply_symmetry(da.values, sym_name))
            if acfg.warp != "off":
                uy, ux, winfo = sample_warp(tuple(da.shape[1:]), float(geometry.attrs["warp_scale_cells"]),
                                            rng_a, acfg.jacobian_bound, acfg.warp,
                                            acfg.warp_amplitude_cells)
                rec.update(winfo)
                if np.any(uy) or np.any(ux):
                    da = da.copy(data=warp_field(da.values, uy, ux))
            if sym_name != "identity" and tcfg.mode != "off" and tcfg.climatology == "multiplier":
                mult0 = mask.multiplier(0, 0, sym_name, tcfg.multiplier_bound)
                da = da.copy(data=(da.values * mult0[None, :, :]).astype(da.dtype, copy=False))
        v0 = np.nan_to_num(da.values.astype(float), nan=0.0)
        peak_cell0 = float(v0.max())
        rec["shift_rejected_peak_cap"] = False
        if tcfg.mode != "off":
            rng_s = np.random.default_rng([int(cfg.seed), i, 104729])
            r_km, fp_km = shift_radius_km(footprint(da), mask.cell_km, tcfg, True)
            dy, dx, sinfo = sample_shift(footprint(da), mask, r_km, rng_s, tcfg)
            rec["shift_radius_km"] = float(r_km); rec["footprint_radius_km"] = float(fp_km)
            if dy or dx:
                from .transpose import shift_field
                before = float(footprint(da).sum())
                from .transpose import _retained_fraction
                retained = _retained_fraction(footprint(da), dy, dx)
                shifted = shift_field(da, dy, dx, fill=tcfg.fill)
                if tcfg.climatology == "multiplier":
                    # the symmetry's own adjustment was applied above; here the shift's
                    mult = mask.multiplier(dy, dx, "identity", tcfg.multiplier_bound)
                    shifted = shifted.copy(data=(shifted.values * mult[None, :, :]).astype(
                        shifted.dtype, copy=False))
                    rec["shift_multiplier_max"] = float(mult.max())
                # The lost volume raises the factor; reject the shift if that
                # would push the peak cell over the cap the template passed.
                vs = np.nan_to_num(shifted.values.astype(float), nan=0.0)
                ms = peak_areal_accumulation(vs.mean(axis=(1, 2)), PEAK_WINDOW_HOURS)
                f_s = float(return_level / ms) if ms > 0 else np.inf
                if peak_cap is not None and f_s * float(vs.max()) > peak_cap and not fallback:
                    rec["shift_rejected_peak_cap"] = True
                    dy, dx = 0, 0
                else:
                    da = shifted
                    rec["shift_retained"] = retained
            rec.update({"shift_dy": int(dy), "shift_dx": int(dx),
                        "shift_km": float(sinfo["shift_km"]) if (dy or dx) else 0.0,
                        "shift_n_allowed": int(sinfo["shift_n_allowed"]),
                        "shift_reach_km": float(sinfo.get("shift_reach_km", 0.0)),
                        "shift_dlogc": float(sinfo["shift_dlogc"]) if (dy or dx) else 0.0})
        rec["shift_deg_y"] = rec["shift_dy"] * sp_y
        rec["shift_deg_x"] = rec["shift_dx"] * sp_x
        v = np.nan_to_num(da.values.astype(float), nan=0.0)
        m0 = peak_areal_accumulation(v.mean(axis=(1, 2)), PEAK_WINDOW_HOURS)
        factor = float(return_level / m0) if m0 > 0 else 1.0
        fv = v * factor
        dmn = fv.mean(axis=(1, 2))
        i0 = int(np.argmax(rolling_sum(dmn, PEAK_WINDOW_HOURS)))
        depth = fv[i0:i0 + PEAK_WINDOW_HOURS].sum(axis=0)
        cen = footprint_centroid(depth)
        rec.update({
            "target_areal": float(return_level),
            "achieved_areal": float(rolling_sum(dmn, PEAK_WINDOW_HOURS).max()),
            "scale_factor": factor,
            "peak_cell_intensity": float(fv.max()),
            "peak_cell_vs_obs": (float(fv.max() / obs_max_cell) if obs_max_cell else None),
            "wet_area_fraction": float((fv > wet_threshold).mean()),
            "centroid_cell_y": None if cen is None else float(cen[0]),
            "centroid_cell_x": None if cen is None else float(cen[1]),
            "centroid_y": None if cen is None else float(np.interp(cen[0], np.arange(da.sizes["y"]), da["y"].values)),
            "centroid_x": None if cen is None else float(np.interp(cen[1], np.arange(da.sizes["x"]), da["x"].values)),
        })
        records.append(rec)
        maps.append(depth.astype("float32"))
        if fields is not None:
            fields.append(da.copy(data=fv.astype("float32")))

    ids = [r["event_id"] for r in records]
    cy = [r["centroid_y"] for r in records if r["centroid_y"] is not None]
    cx = [r["centroid_x"] for r in records if r["centroid_x"] is not None]
    summary = {
        "return_level": float(return_level), "n_templates": len(records),
        "n_eligible": int(len(elig)), "n_distinct_sources": int(len(set(ids))),
        "n_eff_sources": effective_number(ids),
        "centroid_sd": {"y": float(np.std(cy)) if cy else None,
                        "x": float(np.std(cx)) if cx else None},
        "scale_factor": {"min": float(min(r["scale_factor"] for r in records)),
                         "max": float(max(r["scale_factor"] for r in records))},
        "n_shifted": int(sum(1 for r in records if r["shift_dy"] or r["shift_dx"])),
        "n_shift_rejected_peak_cap": int(sum(1 for r in records if r.get("shift_rejected_peak_cap"))),
        "fallback_largest": bool(fallback),
        "augmentation": ({"mode": acfg.mode, "symmetry": acfg.symmetry, "warp": acfg.warp,
                          "warp_scale_cells": float(geometry.attrs["warp_scale_cells"]),
                          "jacobian_bound": acfg.jacobian_bound,
                          "symmetry_counts": {s: int(sum(1 for r in records if r.get("symmetry") == s))
                                              for s in ("identity", "flip_y", "flip_x", "rot180")},
                          "warp_amplitude_median_cells": float(np.median(
                              [r.get("warp_amplitude_cells", 0.0) for r in records])),
                          "warp_amplitude_max_median_cells": float(np.median(
                              [r.get("warp_amplitude_max_cells", 0.0) for r in records])),
                          "self_registration_median_cells": float(geometry.attrs["warp_amplitude_median_cells"])}
                         if geometry is not None else {"mode": "off"}),
        "selection": cfg.selection,
        "n_repeats": int(len(records) - len(set(ids))),
        **corr_stats,
        "n_peak_cell_over_record": (int(sum(1 for r in records
                                            if r["peak_cell_vs_obs"] is not None
                                            and r["peak_cell_vs_obs"] > 1.0))
                                    if obs_max_cell else None),
        "max_scale": cfg.max_scale, "max_peak_cell_ratio": cfg.max_peak_cell_ratio,
        "seed": cfg.seed, "transposition_mode": tcfg.mode,
    }
    return records, maps, summary
