"""Ensemble-level diagnostics of how the retrieved fields were used.

``summarize_transforms`` measures how much each analog was altered. This
module adds what the tail rule and the transposition need reported with every
run: how many distinct observed storms the large synthetic storms come from
(the effective number of sources), whether any token reused its own source,
and how far the storms were moved.
"""

from __future__ import annotations

import numpy as np

from .augment import summarize_augmentation
from .instantiate import summarize_transforms


def effective_number(ids) -> float:
    """``exp`` of the Shannon entropy of the id frequencies: the number of
    equally used sources that would give the same diversity."""
    ids = list(ids)
    if not ids:
        return 0.0
    _, counts = np.unique(np.asarray(ids), return_counts=True)
    p = counts / counts.sum()
    return float(np.exp(-(p * np.log(p)).sum()))


def _q(v) -> dict:
    v = np.asarray(v, dtype=float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return {"n": 0}
    return {"n": int(v.size), "median": float(np.median(v)), "p05": float(np.percentile(v, 5)),
            "p95": float(np.percentile(v, 95)), "min": float(v.min()), "max": float(v.max()),
            "mean": float(v.mean())}


def _sources(recs: list[dict]) -> dict:
    sel = [int(r["event_id"]) for r in recs]
    src = [r.get("source_event_id") for r in recs]
    self_match = [s is not None and int(s) == e for s, e in zip(src, sel)]
    out = {"n_tokens": len(recs), "n_distinct_selected": int(len(set(sel))),
           "n_eff_selected": effective_number(sel),
           "self_match_frac": float(np.mean(self_match)) if recs else 0.0}
    cy = [r.get("centroid_y") for r in recs if r.get("centroid_y") is not None]
    cx = [r.get("centroid_x") for r in recs if r.get("centroid_x") is not None]
    if cy:
        out["centroid_sd_cells"] = {"y": float(np.std(cy)), "x": float(np.std(cx))}
    return out


def _shifts(recs: list[dict]) -> dict:
    elig = [r for r in recs if "shift_radius_km" in r]
    moved = [r for r in elig if r.get("shift_dy", 0) != 0 or r.get("shift_dx", 0) != 0]
    mag = [float(np.hypot(r.get("shift_dy", 0), r.get("shift_dx", 0))) for r in elig]
    km = [float(r.get("shift_km") or 0.0) for r in elig]
    return {"n_eligible": len(elig), "n_moved": len(moved),
            "frac_moved": float(len(moved) / len(elig)) if elig else 0.0,
            "shift_cells": _q(mag) if elig else {"n": 0},
            "shift_km": _q(km) if elig else {"n": 0},
            "radius_km": _q([r.get("shift_radius_km") for r in elig]) if elig else {"n": 0},
            "footprint_radius_km": (_q([r.get("footprint_radius_km") for r in elig
                                       if r.get("footprint_radius_km") is not None])
                                    if elig else {"n": 0}),
            "reach_km": (_q([r.get("shift_reach_km") for r in elig
                             if r.get("shift_reach_km") is not None]) if elig else {"n": 0}),
            "multiplier_max": (_q([r.get("shift_multiplier_max") for r in moved
                                   if r.get("shift_multiplier_max") is not None]) if moved else {"n": 0}),
            "retained": _q([r.get("shift_retained", 1.0) for r in elig]) if elig else {"n": 0},
            "fabricated": _q([r.get("shift_fabricated", 0.0) for r in elig]) if elig else {"n": 0},
            "n_allowed": _q([r.get("shift_n_allowed", 1) for r in elig]) if elig else {"n": 0},
            "dlogc": _q([abs(r.get("shift_dlogc", 0.0)) for r in moved]) if moved else {"n": 0}}


def summarize_instantiation(records: list[dict], large_threshold: float | None = None) -> dict:
    """Transform statistics plus source diversity and shift statistics,
    overall, for the tail tokens (those the tail rule handled) and, when
    ``large_threshold`` is given, for the *large* tokens (token magnitude above
    it) whatever rule instantiated them, so that a run without the tail rule
    can be compared on the same set of tokens."""
    out = {"transform": summarize_transforms(records)}
    if not records:
        return out
    tail = [r for r in records if r.get("tail")]
    ordinary = [r for r in records if not r.get("tail")]
    out["sources"] = {"all": _sources(records)}
    if large_threshold is not None:
        large = [r for r in records if r.get("token_peak24") is not None
                 and float(r["token_peak24"]) > float(large_threshold)]
        out["sources"]["large"] = {**_sources(large), "threshold": float(large_threshold)}
        out["shift_large"] = _shifts(large) if large else {"n_eligible": 0}
    if tail:
        out["sources"]["tail"] = _sources(tail)
        out["tail"] = {
            "n_tail_tokens": len(tail), "frac_tail": float(len(tail) / len(records)),
            "n_fallback_distance": int(sum(int(r.get("tail_fallback", 0) or 0) for r in tail)),
            "n_fallback_to_ordinary": int(sum(1 for r in records if r.get("tail_fallback_ordinary"))),
            "alpha": _q([r["alpha"] for r in tail]),
            "alpha_frac_clipped": float(np.mean([bool(r.get("alpha_clipped")) for r in tail])),
            "distance": _q([r.get("tail_distance") for r in tail if r.get("tail_distance") is not None]),
            "n_candidates": _q([r.get("tail_n_candidates") for r in tail
                                if r.get("tail_n_candidates") is not None]),
        }
    if ordinary:
        out["sources"]["ordinary"] = _sources(ordinary)
    out["shift"] = {"all": _shifts(records)}
    if tail:
        out["shift"]["tail"] = _shifts(tail)
    if ordinary:
        out["shift"]["ordinary"] = _shifts(ordinary)
    out["augmentation"] = summarize_augmentation(records)
    return out
