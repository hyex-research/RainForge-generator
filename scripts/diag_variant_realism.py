#!/usr/bin/env python
"""Event-level realism of the geometric variants.

For each paper region the large tokens of the 100 one-year members (seed = member, as in
the ensembles) are instantiated under the adopted rule (symmetry, deformation, shift) and
under the rule without variants (shift only), and every resulting storm is reduced to
shape and motion statistics that an observed storm has too. The same statistics are
computed for the observed tail pool. For each statistic the two-sample Kolmogorov
distance (Kuiper's V for the circular ones) between the synthetic group and the observed
pool says how far the variants sit from the observed storms, and the no-variant group
says how far the substitution alone already sits.

Shape (from the 24-hour depth map over the peak window): depth-area ratios (mean depth
of the wettest 5 %, 10 % and 25 % of cells over the domain mean), half-maximum footprint
radius (cells), anisotropy (ratio of the principal standard deviations of the
accumulation), orientation axis, coherence, wet fraction (> 1 mm) and grid-scale
roughness (Laplacian variance over variance). Texture: mean lag-one spatial correlation
of the hourly fields. Motion (from the hourly centroid track): speed (km/h), direction and
track length (cells).

Writes projects/diag_variant_realism.json and paper/v3/figures/fig_variant_realism.{pdf,png}.

    python scripts/diag_variant_realism.py [--members 100]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.stats import ks_2samp  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import ensemble_eval as E  # noqa: E402
import paper_regions as PR  # noqa: E402
from rainforge_core.generation import grid_cell_km  # noqa: E402
from rainforge_core.events.features import PEAK_WINDOW_HOURS  # noqa: E402
from rainforge_core.generation.augment import peak_window_start, storm_geometry  # noqa: E402
from rainforge_core.generation.instantiate import _load_event_slice  # noqa: E402
from rainforge_core.models import ModelConfig, fit_semi_markov, sample_event_sequence  # noqa: E402
from rainforge_core.retrieval import (  # noqa: E402
    RetrievalConfig, TailConfig, build_retrieval_index, build_tail_pool, build_token, is_tail)

plt.rcParams.update({"font.size": 7.5, "axes.titlesize": 7.5})
OUT_JSON = ROOT / "projects/diag_variant_realism.json"
OUT_FIG = ROOT / "paper/v3/figures"
FEATURES = [  # (key, label, circular)
    ("dad05", "depth-area ratio, wettest 5%", False),
    ("dad10", "depth-area ratio, wettest 10%", False),
    ("dad25", "depth-area ratio, wettest 25%", False),
    ("r_half", "half-maximum radius (cells)", False),
    ("aniso", "anisotropy", False),
    ("axis", "orientation axis", True),
    ("coherence", "coherence", False),
    ("wet_frac", "wet fraction (> 1 mm)", False),
    ("rough", "grid-scale roughness", False),
    ("lag1", "lag-one correlation (hourly)", False),
    ("speed", "speed (km/h)", False),
    ("direction", "motion direction", True),
    ("track", "track length (cells)", False),
]
PLOT = ["dad10", "r_half", "aniso", "rough", "lag1", "speed"]


def features(v: np.ndarray, cell_km) -> dict:
    v = np.nan_to_num(v.astype(float), nan=0.0)
    i0 = peak_window_start(v)
    depth = v[i0:i0 + PEAK_WINDOW_HOURS].sum(axis=0)
    n = depth.size
    d = np.sort(depth.ravel())[::-1]
    cm = np.cumsum(d) / np.arange(1, n + 1)
    mean = float(d.mean()) if d.mean() > 0 else np.nan
    out = {f"dad{int(a*100):02d}": float(cm[max(int(a * n) - 1, 0)] / mean) for a in (0.05, 0.10, 0.25)}
    g = storm_geometry(v, cell_km)
    out.update({"r_half": g["r_half_cells"], "aniso": np.nan, "axis": g["axis"], "coherence": g["coherence"],
                "speed": g["speed_km_h"], "direction": g["direction"], "track": g["track_cells"]})
    yy, xx = np.indices(depth.shape)
    tot = depth.sum()
    if tot > 0:
        cov = np.cov(np.vstack([yy.ravel(), xx.ravel()]), aweights=depth.ravel() + 1e-12)
        ev = np.linalg.eigvalsh(cov)
        out["aniso"] = float(np.sqrt(ev[1] / max(ev[0], 1e-9)))
    out["wet_frac"] = float((depth > 1.0).mean())
    lap = depth[1:-1, 1:-1] * 4 - depth[:-2, 1:-1] - depth[2:, 1:-1] - depth[1:-1, :-2] - depth[1:-1, 2:]
    out["rough"] = float(lap.var() / depth.var()) if depth.var() > 0 else np.nan
    cs = []
    for f in v:
        if f.std() <= 0 or (f > 0.1).mean() < 0.05:
            continue
        c1 = np.corrcoef(f[1:, :].ravel(), f[:-1, :].ravel())[0, 1]
        c2 = np.corrcoef(f[:, 1:].ravel(), f[:, :-1].ravel())[0, 1]
        cs.append(0.5 * (c1 + c2))
    out["lag1"] = float(np.mean(cs)) if cs else np.nan
    return out


def kuiper(a: np.ndarray, b: np.ndarray, period: float) -> float:
    """Two-sample Kuiper statistic V = D+ + D- on the circle (rotation invariant)."""
    a = np.sort(np.mod(a, period)); b = np.sort(np.mod(b, period))
    grid = np.concatenate([a, b])
    Fa = np.searchsorted(a, grid, side="right") / a.size
    Fb = np.searchsorted(b, grid, side="right") / b.size
    return float((Fa - Fb).max() + (Fb - Fa).max())


def synthetic(region: str, members: int, augment: str):
    project = PR.require_adopted(PR.project_dir(region), region)
    obs = E._load_obs(project)
    cat = E._find_typed_catalog(project); paths = E._build_event_paths(project)
    model = fit_semi_markov(cat, ModelConfig(condition_on="month", couple_event_attrs=True))
    index = build_retrieval_index(cat, RetrievalConfig(features=E.RETRIEVAL_FEATURES))
    ap = argparse.ArgumentParser(); E.add_instantiation_args(ap)
    a = ap.parse_args([]); a.tail_rule = True; a.transpose = "tail"; a.top_k = 15
    a.strategy = "nearest"; a.augment = augment
    inst = E.build_instantiator(cat, index, paths, a, obs)
    cell_km = grid_cell_km(obs)
    rows = []
    for m in range(members):
        seq = sample_event_sequence(model, "2020-01-01", "2020-12-31T23:00", seed=m)
        for _, row in seq.iterrows():
            tok = build_token(row, cat, tuple(f for f in E.RETRIEVAL_FEATURES if f != "duration_hours"))
            if not is_tail(tok, inst.pool):
                continue
            da, info = inst.instantiate(row, seed=m)
            if not info["tail"]:
                continue
            r = features(da.values, cell_km)
            r.update(member=m, symmetry=info.get("symmetry"), warp=info.get("warp_amplitude_cells", 0.0),
                     shift_km=info.get("shift_km", 0.0))
            rows.append(r)
    return rows, inst.pool, paths, cell_km


def observed(pool, paths, cell_km):
    return [features(_load_event_slice(int(e), paths).values, cell_km) for e in pool.members["event_id"]]


def compare(obs_rows, syn_rows):
    out = {}
    for key, _, circ in FEATURES:
        a = np.array([r[key] for r in obs_rows], float); b = np.array([r[key] for r in syn_rows], float)
        a, b = a[np.isfinite(a)], b[np.isfinite(b)]
        if circ:
            period = np.pi if key == "axis" else 2 * np.pi
            out[key] = {"stat": kuiper(a, b, period), "kind": "kuiper", "n_obs": int(a.size), "n_syn": int(b.size)}
        else:
            ks = ks_2samp(a, b)
            out[key] = {"stat": float(ks.statistic), "p": float(ks.pvalue), "kind": "ks",
                        "n_obs": int(a.size), "n_syn": int(b.size),
                        "median_obs": float(np.median(a)), "median_syn": float(np.median(b))}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--members", type=int, default=100)
    args = ap.parse_args()
    result = {}
    data = {}
    for region in PR.REGIONS:
        syn_v, pool, paths, cell_km = synthetic(region, args.members, "tail")
        syn_n, _, _, _ = synthetic(region, args.members, "off")
        obs_rows = observed(pool, paths, cell_km)
        data[region] = (obs_rows, syn_n, syn_v)
        result[region] = {"project": PR.ADOPTED[region], "n_observed": len(obs_rows), "n_synthetic": len(syn_v),
                          "variants": compare(obs_rows, syn_v), "no_variants": compare(obs_rows, syn_n),
                          "symmetry_counts": {s: int(sum(1 for r in syn_v if r["symmetry"] == s))
                                              for s in ("identity", "flip_y", "flip_x", "rot180")},
                          "warp_median_cells": float(np.median([r["warp"] for r in syn_v]))}
        print(region, "obs", len(obs_rows), "syn", len(syn_v), flush=True)
        for key, lab, circ in FEATURES:
            v, n = result[region]["variants"][key], result[region]["no_variants"][key]
            print(f"   {lab:32s} variants {v['stat']:.3f}   no variants {n['stat']:.3f}" +
                  ("" if circ else f"   (median obs {v['median_obs']:.2f}, variants {v['median_syn']:.2f}, no var. {n['median_syn']:.2f})"), flush=True)
    OUT_JSON.write_text(json.dumps(result, indent=1, default=float))
    # figure: ECDFs of six statistics per region
    fig, axes = plt.subplots(len(PR.REGIONS), len(PLOT), figsize=(8.6, 6.4),
                             gridspec_kw={"hspace": 0.55, "wspace": 0.3, "left": 0.07, "right": 0.99,
                                          "top": 0.93, "bottom": 0.07})
    labels = dict((k, l) for k, l, _ in FEATURES)
    for i, region in enumerate(PR.REGIONS):
        obs_rows, syn_n, syn_v = data[region]
        for j, key in enumerate(PLOT):
            ax = axes[i, j]
            for rows, color, ls, name in ((obs_rows, "0.25", "-", "observed tail set"),
                                          (syn_n, "tab:orange", "--", "rule without variants"),
                                          (syn_v, "tab:red", "-", "adopted rule")):
                x = np.sort(np.array([r[key] for r in rows], float)); x = x[np.isfinite(x)]
                ax.step(x, np.arange(1, x.size + 1) / x.size, where="post", color=color, ls=ls, lw=1.1, label=name)
            v = result[region]["variants"][key]["stat"]; n = result[region]["no_variants"][key]["stat"]
            ax.text(0.97, 0.06, f"$D$ {v:.2f} / {n:.2f}", transform=ax.transAxes, ha="right", va="bottom", fontsize=6.5)
            ax.set_ylim(0, 1); ax.tick_params(labelsize=6.5)
            if i == 0:
                ax.set_title(labels[key], fontsize=7.0)
            if j == 0:
                ax.set_ylabel(f"$\\bf{{{'abc'[i]}}}$  {PR.DISPLAY[region]}\nECDF", fontsize=7.0)
    axes[0, 0].legend(fontsize=6.0, loc="upper left", frameon=False)
    fig.suptitle("Event-level statistics of the large synthetic storms against the observed tail set "
                 "(Kolmogorov distance to the observed set: adopted rule / rule without variants)", fontsize=8.0)
    OUT_FIG.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT_FIG / f"fig_variant_realism.{ext}", dpi=250, bbox_inches="tight")
    print(f"[fig] {OUT_FIG}/fig_variant_realism.pdf  [json] {OUT_JSON}")


if __name__ == "__main__":
    main()
