"""One place where a generated token becomes a real field.

``TokenInstantiator`` is the single implementation of the micro layer used by
the evaluation scripts, the shipped pipeline and the diagnostics: build the
token, decide whether it is a tail token, pick the analog (ordinary nearest
rule or the upper-tail rule), draw a shift if transposition is on, and apply
the bounded transform. With the tail rule and the transposition off it
reproduces the plain ``retrieve -> select_best_match -> instantiate_event``
path bit for bit (the same seeds feed the same calls).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import xarray as xr

from ..exceptions import ValidationError
from ..retrieval import (
    RetrievalIndex, TailConfig, TailPool, build_tail_pool, build_token, is_tail,
    retrieve_similar_events, select_best_match, select_tail_analog, token_source_id,
)
from ..retrieval.token import DEFAULT_TOKEN_FEATURES
from .augment import (
    AugmentationConfig, draw_symmetry, pool_geometry, sample_warp, storm_geometry,
)
from .instantiate import _load_event_slice, instantiate_event_with_transform
from .transpose import ClimatologyMask, TranspositionConfig, grid_cell_km, sample_shift, shift_radius_km

TAIL_SEED_SALT = 7919
SHIFT_SEED_SALT = 104729
AUGMENT_SEED_SALT = 1299709


@dataclass
class TokenInstantiator:
    catalog: pd.DataFrame
    index: RetrievalIndex
    event_paths: dict[int, str]
    top_k: int = 15
    strategy: str = "nearest"
    max_intensity_scale: float | None = 5.0
    tail_config: TailConfig | None = None
    transposition: TranspositionConfig | None = None
    mask: ClimatologyMask | None = None
    augmentation: AugmentationConfig | None = None
    """Geometric variants (symmetry, deformation); ``None`` = off."""
    token_features: tuple[str, ...] = DEFAULT_TOKEN_FEATURES
    magnitude_column: str = "peak24_areal"
    """Token column recorded as ``token_peak24`` in every record (diagnostics), so
    the large tokens of a run without the tail rule can be identified too."""

    def __post_init__(self) -> None:
        self.pool: TailPool | None = (
            build_tail_pool(self.catalog, self.tail_config) if self.tail_config else None)
        # Least-used-first state: per member (keyed by the seed), how many
        # large tokens each pool event has instantiated. Deterministic given
        # the order in which the member's tokens are instantiated (sequence
        # order).
        self._used: dict[int, dict[int, int]] = {}
        self.augmentation = self.augmentation or AugmentationConfig(mode="off")
        # storm geometry (motion, orientation, deformation amplitude) of the
        # pool members, built on first use; non-pool events are added as met
        self._geometry: pd.DataFrame | None = None
        self._geometry_extra: dict[int, dict] = {}
        self._cell_km: tuple[float, float] | None = None
        self.transposition = self.transposition or TranspositionConfig()
        if self.augmentation.mode == "tail" and self.pool is None:
            raise ValidationError("Augmentation mode 'tail' needs the tail rule (tail_config)")
        if self.transposition.mode != "off" and self.mask is None:
            raise ValidationError("Transposition needs a climatology mask")
        if self.transposition.mode == "tail" and self.pool is None:
            raise ValidationError("Transposition mode 'tail' needs the tail rule (tail_config)")

    # ── description for provenance ───────────────────────────────────────
    def summary(self) -> dict:
        if self.augmentation.mode != "off" and self._geometry is None and self.event_paths:
            self.geometry()        # the calibrated scale belongs in the record
        return {
            "top_k": self.top_k, "strategy": self.strategy,
            "max_intensity_scale": self.max_intensity_scale,
            "tail_rule": self.pool.summary() if self.pool is not None else None,
            "tail_alpha_bounds": (list(self.pool.config.alpha_bounds)
                                  if self.pool is not None else None),
            "tail_rescale_on": (self.pool.config.rescale_on if self.pool is not None else None),
            "augmentation": {
                "mode": self.augmentation.mode, "symmetry": self.augmentation.symmetry,
                "warp": self.augmentation.warp,
                "warp_scale_cells": (None if self._geometry is None
                                     else float(self._geometry.attrs["warp_scale_cells"])),
                "warp_amplitude_median_cells": (None if self._geometry is None else
                                                float(self._geometry.attrs["warp_amplitude_median_cells"])),
                "jacobian_bound": self.augmentation.jacobian_bound,
                "self_registration_median_cells": (
                    None if self._geometry is None else
                    float(self._geometry.attrs["warp_amplitude_median_cells"])),
            },
            "transposition": {
                "mode": self.transposition.mode,
                "radius_mode": self.transposition.radius_mode,
                "placement": self.transposition.placement,
                "climatology": self.transposition.climatology,
                "radius_factor_tail": self.transposition.radius_factor_tail,
                "radius_factor_all": self.transposition.radius_factor_all,
                "footprint_fraction": self.transposition.footprint_fraction,
                "radius_min_km": self.transposition.radius_min_km,
                "radius_min_km_all": self.transposition.radius_min_km_all,
                "radius_max_km": self.transposition.radius_max_km,
                "radius_km_tail": self.transposition.radius_km_tail,
                "radius_km_all": self.transposition.radius_km_all,
                "min_retained_volume": self.transposition.min_retained_volume,
                "climatology_tolerance": self.transposition.climatology_tolerance,
                "multiplier_bound": self.transposition.multiplier_bound,
                "anchor": self.transposition.anchor,
                "fill": self.transposition.fill,
                "mask": self.mask.summary() if self.mask is not None else None,
            },
        }

    # ── storm geometry for the augmentation ──────────────────────────────
    def cell_km(self) -> tuple[float, float]:
        if self._cell_km is None:
            if self.mask is not None:
                self._cell_km = tuple(self.mask.cell_km)
            else:
                first = next(iter(self.event_paths))
                self._cell_km = grid_cell_km(_load_event_slice(int(first), self.event_paths),
                                             self.transposition.coords)
        return self._cell_km

    def geometry_pool(self) -> TailPool:
        """The pool whose storms define directions, orientations and the
        deformation scale: the tail pool, or a default one when the tail rule
        is off (mode ``all``)."""
        if self.pool is not None:
            return self.pool
        if getattr(self, "_geometry_pool", None) is None:
            self._geometry_pool = build_tail_pool(self.catalog, TailConfig())
        return self._geometry_pool

    def geometry(self) -> pd.DataFrame:
        """Geometry table of the pool (built once)."""
        if self._geometry is None:
            pool = self.geometry_pool()
            self._geometry = pool_geometry(pool.members, self.event_paths, self.cell_km(),
                                           self.augmentation, pool.config.event_id_column)
        return self._geometry

    def storm_geometry_of(self, event_id: int) -> dict:
        g = self.geometry()
        col = self.geometry_pool().config.event_id_column
        hit = g[g[col] == int(event_id)]
        if len(hit):
            return hit.iloc[0].to_dict()
        if int(event_id) not in self._geometry_extra:
            self._geometry_extra[int(event_id)] = storm_geometry(
                _load_event_slice(int(event_id), self.event_paths), self.cell_km(), self.augmentation,
                scale_cells=float(g.attrs["warp_scale_cells"]))
        return self._geometry_extra[int(event_id)]

    def draw_augmentation(self, event_id: int, rng: np.random.Generator, shape: tuple[int, int]
                          ) -> tuple[str, tuple[np.ndarray, np.ndarray] | None, dict]:
        """One symmetry and one deformation for a token instantiated from
        ``event_id``; records the admissible set and the warp statistics."""
        cfg = self.augmentation
        geom = self.storm_geometry_of(event_id)
        g = self.geometry()
        name, info = draw_symmetry(geom, g, cfg, rng, self.cell_km())
        warp = None
        if cfg.warp != "off":
            uy, ux, winfo = sample_warp(shape, float(g.attrs["warp_scale_cells"]), rng,
                                        cfg.jacobian_bound, cfg.warp, cfg.warp_amplitude_cells)
            warp = (uy, ux)
            info.update(winfo)
            info["self_registration_cells"] = float(geom.get("warp_amplitude_cells", np.nan))
        return name, warp, info

    def reset_member(self, seed: int | None = None) -> None:
        """Forget the cycle-rule state of one member (``seed``) or of all members."""
        if seed is None:
            self._used.clear()
        else:
            self._used.pop(int(seed), None)

    # ── the micro layer for one token ────────────────────────────────────
    def instantiate(self, row: pd.Series, seed: int) -> tuple[xr.DataArray, dict]:
        token_index = int(row.get("event_id", 0))
        target_dur = max(1, int(round(float(row["duration_hours"]))))
        tok = build_token(row, self.catalog, self.token_features)
        source_id = token_source_id(tok)

        mcol = (self.pool.config.magnitude_column if self.pool is not None
                else self.magnitude_column)
        info: dict = {"token_index": token_index, "seed": int(seed),
                      "source_event_id": source_id, "tail": False,
                      "token_peak24": (float(tok[mcol]) if mcol in tok.index
                                       and pd.notna(tok[mcol]) else None)}

        # 1. tail rule
        eid: int | None = None
        tail = self.pool is not None and is_tail(tok, self.pool)
        if tail:
            rng = np.random.default_rng([int(seed), token_index, TAIL_SEED_SALT])
            used = (self._used.setdefault(int(seed), {})
                    if self.pool.config.draw == "cycle" else None)
            sel, tinfo = select_tail_analog(tok, self.pool, rng, exclude_event_id=source_id,
                                            used=used)
            info.update(tinfo)
            if sel is None:
                info["tail_fallback_ordinary"] = tinfo.get("reason", "no_candidate")
                tail = False
            else:
                eid = int(sel[self.pool.config.event_id_column])
        info["tail"] = bool(tail)

        # 2. ordinary rule (unchanged path)
        if eid is None:
            cands = retrieve_similar_events(tok, self.index, top_k=self.top_k)
            if cands.empty:
                eid = int(self.catalog["event_id"].sample(1, random_state=seed).iloc[0])
                info["retrieval_fallback_random"] = True
            else:
                best = select_best_match(cands, strategy=self.strategy,
                                         seed=seed + token_index, target_duration=target_dur)
                eid = int(best["event_id"])
                info["retrieval_distance"] = float(best["_distance"])
                info["retrieval_fallback_level"] = int(best["_fallback_level"])

        # 3. geometric variant (symmetry, deformation)
        amode = self.augmentation.mode
        aug_on = (amode == "all") or (amode == "tail" and tail)
        symmetry, warp = None, None
        if aug_on:
            rng_a = np.random.default_rng([int(seed), token_index, AUGMENT_SEED_SALT])
            shape = (self.mask.shape if self.mask is not None
                     else tuple(self.geometry().attrs.get("shape") or
                                _load_event_slice(eid, self.event_paths).shape[1:]))
            symmetry, warp, ainfo = self.draw_augmentation(eid, rng_a, tuple(shape))
            info.update(ainfo)

        # 4. shift
        mode = self.transposition.mode
        shift_on = (mode == "all") or (mode == "tail" and tail)
        sampler = None
        if shift_on:
            rng_s = np.random.default_rng([int(seed), token_index, SHIFT_SEED_SALT])
            cfg_t, mask, tail_flag = self.transposition, self.mask, bool(tail)

            def sampler(acc, _rng=rng_s):
                # radius in km, scaled with this storm's footprint (or fixed)
                r_km, fp_km = shift_radius_km(acc, mask.cell_km, cfg_t, tail_flag)
                dy, dx, si = sample_shift(acc, mask, r_km, _rng, cfg_t)
                si["footprint_radius_km"] = fp_km
                return dy, dx, si

        # 5. rescale target
        target_mean = (float(row["mean_intensity"]) if "mean_intensity" in row.index
                       and pd.notna(row["mean_intensity"]) else None)
        target_peak24 = None
        bounds = None
        if tail and self.pool.config.rescale_on == "peak24_areal":
            target_peak24 = float(tok[self.pool.config.magnitude_column])
            target_mean = None
            bounds = tuple(self.pool.config.alpha_bounds)
        elif tail:
            bounds = tuple(self.pool.config.alpha_bounds)

        # Length of a tail analog. A multi-day storm resampled hour by hour to
        # another duration loses its 24-hour cycle, so by default the analog
        # keeps its native length and only its first (h_tok - h_src) mod 24
        # frames are dropped, which puts every frame back on the clock hour it
        # was observed at (the token's sampled duration is overridden).
        daily, drop, phase, dur_arg = False, 0, 0, target_dur
        if tail:
            mode = self.pool.config.duration_mode
            h_tok = tok.get("start_hour")
            h_src = sel.get("start_hour") if "start_hour" in sel.index else None
            have_h = (h_tok is not None and h_src is not None
                      and pd.notna(h_tok) and pd.notna(h_src))
            # frame i of the analog was observed at clock hour h_src + i; the
            # token's frame j sits at h_tok + j; equal clock hours need
            # i = j + (h_tok - h_src) mod 24
            offset = ((int(round(float(h_tok))) - int(round(float(h_src)))) % 24) if have_h else 0
            if mode == "native":
                dur_arg = None
                src_len = int(sel["duration_hours"]) if "duration_hours" in sel.index else 0
                drop = offset if (src_len - offset) >= 24 else 0
            elif mode == "token_daily":
                daily, phase = True, offset
        multiplier = None
        if shift_on and self.transposition.climatology == "multiplier":
            sym_name = symmetry or "identity"
            multiplier = lambda dy, dx, _m=self.mask, _s=sym_name, _b=self.transposition.multiplier_bound: \
                _m.multiplier(dy, dx, _s, _b)
        da, tr = instantiate_event_with_transform(
            eid, self.event_paths, target_duration=dur_arg,
            target_mean_intensity=target_mean, max_intensity_scale=self.max_intensity_scale,
            shift_sampler=sampler, shift_fill=self.transposition.fill,
            shift_multiplier=multiplier,
            target_peak24=target_peak24, intensity_bounds=bounds,
            day_preserving=daily, phase_hours=phase, drop_leading_hours=drop,
            symmetry=symmetry, warp=warp,
        )
        if tail:
            tr["tail_duration_mode"] = self.pool.config.duration_mode
            tr["token_duration"] = int(target_dur)
        info.update(tr)
        info["self_match"] = bool(source_id is not None and int(source_id) == int(eid))
        if shift_on:
            info.setdefault("shift_radius_km", 0.0)
        return da, info
