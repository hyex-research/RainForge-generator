#!/usr/bin/env python
"""The measurements behind the transposition and variant rules of Supplement S1.5, in
one registered result file (projects/diag_variant_evidence.json), from the adopted projects.

Per region:
  tolerance      shifts the retained/filled rule admits for every tail-pool storm, and how many of
                 them the earlier hard climatology tolerance (|d ln C| <= ln 1.3 at the centroid)
                 would reject; the range of ln C over the domain (multiplier max/min)
  multiplier     the largest multiplier met by the moved large tokens of the adopted 100-member run
  geometry       tail-pool storm motion (median speed km/h, direction standard deviation deg),
                 pattern coherence (median), deformation scale (median half-maximum footprint
                 radius, cells), self-registration residual (median, cells), admissible symmetries
                 per storm (median)
  day_to_day     median pattern correlation of a large storm's peak-day 24-h map with its own
                 adjacent day (storms with at least two days)
  resampling     lag-one spatial correlation and grid-scale roughness of the twelve largest
                 tail storms' hourly fields: original, bilinear warp, nearest-neighbour warp

    python scripts/diag_variant_evidence.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import xarray as xr
from scipy.ndimage import map_coordinates

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import ensemble_eval as E  # noqa: E402
import paper_regions as PR  # noqa: E402
from rainforge_core.generation import grid_cell_km  # noqa: E402
from rainforge_core.generation.augment import (  # noqa: E402
    AugmentationConfig, admissible_symmetries, peak_window_start, pool_geometry, sample_warp, warp_field)
from rainforge_core.generation.instantiate import _load_event_slice  # noqa: E402
from rainforge_core.generation.transpose import (  # noqa: E402
    TranspositionConfig, build_climatology_mask_from_record, candidate_shifts, domain_diagonal_km, footprint)
from rainforge_core.retrieval import TailConfig, build_tail_pool  # noqa: E402

OUT = ROOT / "projects/diag_variant_evidence.json"


def corr(a, b):
    a = a.ravel() - a.mean(); b = b.ravel() - b.mean()
    d = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / d) if d > 0 else 0.0


def lag1(v):
    out = []
    for f in v:
        if f.std() <= 0 or (f > 0.1).mean() < 0.05:
            continue
        out.append(0.5 * (np.corrcoef(f[1:, :].ravel(), f[:-1, :].ravel())[0, 1]
                          + np.corrcoef(f[:, 1:].ravel(), f[:, :-1].ravel())[0, 1]))
    return float(np.mean(out)) if out else np.nan


def roughness(v):
    out = []
    for f in v:
        if f.std() <= 0 or (f > 0.1).mean() < 0.05:
            continue
        lap = f[1:-1, 1:-1] * 4 - f[:-2, 1:-1] - f[2:, 1:-1] - f[1:-1, :-2] - f[1:-1, 2:]
        out.append(lap.var() / f.var())
    return float(np.mean(out)) if out else np.nan


def warp_bilinear(v, uy, ux):
    nt, ny, nx = v.shape
    yy, xx = np.indices((ny, nx), dtype=float)
    out = np.empty_like(v, dtype=float)
    for t in range(nt):
        out[t] = map_coordinates(v[t], [yy + uy, xx + ux], order=1, mode="reflect")
    return np.clip(out, 0, None)


def main():
    result = {}
    for region in PR.REGIONS:
        project = PR.require_adopted(PR.project_dir(region), region)
        obs = E._load_obs(project)
        cat = E._find_typed_catalog(project); paths = E._build_event_paths(project)
        pool = build_tail_pool(cat, TailConfig())
        mask = build_climatology_mask_from_record(obs, TranspositionConfig())
        cell_km = grid_cell_km(obs)
        diag = domain_diagonal_km(mask.shape, mask.cell_km)
        c_tol = TranspositionConfig(climatology="tolerance", anchor="centroid")
        c_adopt = TranspositionConfig()
        fields = {int(e): np.nan_to_num(_load_event_slice(int(e), paths).values.astype(float), nan=0.0)
                  for e in pool.members["event_id"]}
        # tolerance against the adopted rule
        n_adm, n_rej, n_storms = 0, 0, 0
        for e, v in fields.items():
            acc = footprint(v)
            adm = {(q["dy"], q["dx"]) for q in candidate_shifts(acc, mask, diag, c_adopt) if q["allowed"]}
            tol = {(q["dy"], q["dx"]) for q in candidate_shifts(acc, mask, diag, c_tol) if q["allowed"]}
            rej = len(adm - tol); n_adm += len(adm); n_rej += rej; n_storms += rej > 0
        lnc = float(mask.log_c.max() - mask.log_c.min())
        # multiplier met by the adopted run's moved large tokens
        mfile = project / "evaluation/tail_tail_n100/ensemble_metrics.json"
        mult = None
        if mfile.exists():
            sh = json.loads(mfile.read_text())["instantiation"]["shift"].get("tail", {})
            mult = (sh.get("multiplier_max") or {}).get("max")
        # geometry
        g = pool_geometry(pool.members, paths, cell_km, AugmentationConfig())
        moving = g[g["track_cells"] >= 1.0]
        n_adm_sym = [len(admissible_symmetries(r.to_dict(), g, AugmentationConfig(), cell_km)) for _, r in g.iterrows()]
        # day-to-day correlation of the peak-day map
        dd = []
        for e, v in fields.items():
            i0 = peak_window_start(v); d24 = v[i0:i0 + 24].sum(0)
            if v.shape[0] - i0 >= 48:
                dd.append(corr(d24, v[i0 + 24:i0 + 48].sum(0)))
            if i0 >= 24:
                dd.append(corr(d24, v[i0 - 24:i0].sum(0)))
        # resampling test on the twelve largest storms
        top = pool.members.sort_values("peak24_areal", ascending=False)["event_id"].astype(int).tolist()[:12]
        scale = float(g.attrs["warp_scale_cells"])
        res = {"orig": [], "bilinear": [], "nearest": []}
        for i, e in enumerate(top):
            v = fields[e][:240]
            uy, ux, info = sample_warp(v.shape[1:], scale, np.random.default_rng(i), 2.0, "max")
            for k, w in (("orig", v), ("bilinear", warp_bilinear(v, uy, ux)), ("nearest", warp_field(v, uy, ux))):
                res[k].append((lag1(w), roughness(w)))
        result[region] = {
            "project": PR.ADOPTED[region], "pool_size": int(pool.size),
            "tolerance": {"admissible_shifts": int(n_adm), "rejected_by_tolerance": int(n_rej),
                          "storms_affected": int(n_storms), "lnC_range": lnc,
                          "C_max_over_min": float(np.exp(lnc))},
            "multiplier_max_adopted_run": mult,
            "geometry": {"speed_km_h_median": float(moving["speed_km_h"].median()),
                         "direction_sd_deg": float(np.rad2deg(moving["direction"].std())),
                         "coherence_median": float(g["coherence"].median()),
                         "warp_scale_cells": scale,
                         "self_registration_median_cells": float(g.attrs["warp_amplitude_median_cells"]),
                         "admissible_symmetries_median": float(np.median(n_adm_sym)),
                         "admissible_symmetries_all4_frac": float(np.mean(np.array(n_adm_sym) == 4))},
            "day_to_day": {"n_pairs": len(dd), "corr_median": float(np.median(dd)) if dd else None,
                           "corr_p25_p75": [float(np.percentile(dd, 25)), float(np.percentile(dd, 75))] if dd else None},
            "resampling": {k: {"lag1_corr": float(np.nanmean([a for a, _ in r])),
                               "roughness": float(np.nanmean([b for _, b in r]))} for k, r in res.items()},
        }
        print(region, json.dumps(result[region], indent=None, default=float)[:900], flush=True)
    OUT.write_text(json.dumps(result, indent=1, default=float))
    print(f"[json] {OUT}")


if __name__ == "__main__":
    main()
