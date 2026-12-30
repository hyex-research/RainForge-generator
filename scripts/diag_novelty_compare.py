#!/usr/bin/env python
"""Novelty comparison: RainForge generator vs the `resample` baseline, with an
arid-robust *wet-window* variant.

Answers two things the plain distance metrics (baselines.py) cannot:

1. **Is RainForge's fidelity-tie with `resample` actually replay?**  We run the
   SAME 30-day-window nearest-neighbour memorization test on BOTH the RainForge
   ensemble and the `resample` baseline (which stitches *real* event slices). If
   resample's memorization rate is high while RainForge's is ~0, the generator
   earns its keep: same fidelity, genuine novelty.

2. **Fix the arid confound.**  In a desert most 30-day windows are ~all-dry, so
   any method trivially "matches" observed dry windows -> inflated memorization
   (saudi showed 28%). The *wet-window* variant evaluates novelty only on
   windows whose total domain-mean precip exceeds the observed-window median, so
   the metric reflects whether *rainy* stretches are novel, not whether dry
   stretches look alike. Applied uniformly to every region.

Usage:
  python scripts/diag_novelty_compare.py --project projects/saudi_v2 --members 24
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

sys.path.insert(0, str(Path(__file__).resolve().parent))
import diag_novelty as DN          # noqa: E402  reuse _generate/_daily/_windows
import baselines as B              # noqa: E402  reuse gen_resample_member/_gap_pool
import ensemble_eval as E          # noqa: E402
from rainforge_core.models import ModelConfig, fit_semi_markov  # noqa: E402
from rainforge_core.retrieval import RetrievalConfig, build_retrieval_index  # noqa: E402

WIN = DN.WIN  # 30-day windows


def _win_totals(daily_raw: np.ndarray, w: int) -> np.ndarray:
    """Total (sum) domain-mean precip per non-overlapping window (raw units)."""
    n = (len(daily_raw) // w) * w
    return daily_raw[:n].reshape(-1, w).sum(axis=1)


def _novelty(sim_cubes, obs_daily, mu, sd, wet_thr):
    """Return full + wet-window novelty stats for a set of synthetic cubes."""
    obs_W = DN._windows((obs_daily - mu) / sd, WIN)
    obs_tot = _win_totals(obs_daily, WIN)
    obs_wet = obs_tot >= wet_thr

    D_oo = cdist(obs_W, obs_W); np.fill_diagonal(D_oo, np.inf)
    nn_oo = D_oo.min(axis=1) / np.sqrt(WIN)

    sim_W, sim_tot = [], []
    for c in sim_cubes:
        d = DN._daily(c)
        sim_W.append(DN._windows((d - mu) / sd, WIN))
        sim_tot.append(_win_totals(d, WIN))
    sim_W = np.vstack(sim_W); sim_tot = np.concatenate(sim_tot)
    nn_so = cdist(sim_W, obs_W).min(axis=1) / np.sqrt(WIN)
    sim_wet = sim_tot >= wet_thr

    def block(nn_o_ref, nn_s, label):
        thr = np.percentile(nn_o_ref, 1)
        return {
            "label": label,
            "obs_nn_median": float(np.median(nn_o_ref)),
            "sim_nn_median": float(np.median(nn_s)),
            "ratio": float(np.median(nn_s) / (np.median(nn_o_ref) + 1e-12)),
            "memorization_rate": float((nn_s < thr).mean()),
            "n_windows": int(len(nn_s)),
        }

    full = block(nn_oo, nn_so, "full")
    wet = block(nn_oo[obs_wet], nn_so[sim_wet], "wet-window")
    return full, wet, float(obs_wet.mean()), float(sim_wet.mean())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project", required=True, type=Path)
    ap.add_argument("--members", type=int, default=24)
    ap.add_argument("--year", type=int, default=2020)
    ap.add_argument("--top-k", type=int, default=15)
    ap.add_argument("--strategy", default="nearest")
    args = ap.parse_args()
    project = args.project.resolve()

    obs = E._load_obs(project)
    catalog = E._find_typed_catalog(project)
    event_paths = E._build_event_paths(project)
    start, end = f"{args.year}-01-01", f"{args.year}-12-31T23:00"

    obs_daily = DN._daily(obs)
    mu, sd = obs_daily.mean(), obs_daily.std() + 1e-9
    wet_thr = float(np.median(_win_totals(obs_daily, WIN)))

    # ── RainForge ensemble ───────────────────────────────────────────────
    model = fit_semi_markov(catalog, ModelConfig(condition_on="month", couple_event_attrs=True))
    index = build_retrieval_index(catalog, RetrievalConfig(features=E.RETRIEVAL_FEATURES))
    rf_cubes = []
    for m in range(args.members):
        cube, _ = DN._generate(model, index, catalog, event_paths, start, end,
                               m, args.top_k, args.strategy)
        if cube is not None:
            rf_cubes.append(cube)
    print(f"[rainforge] {len(rf_cubes)} members", flush=True)

    # ── resample baseline ensemble ───────────────────────────────────────
    gaps = B._gap_pool(catalog)
    rs_cubes = []
    for m in range(args.members):
        cube, _ = B.gen_resample_member(catalog, event_paths, gaps, start, end, seed=m)
        if cube is not None:
            rs_cubes.append(cube)
        print(f"  resample member {m+1}/{args.members}", flush=True)
    print(f"[resample] {len(rs_cubes)} members", flush=True)

    rf_full, rf_wet, obs_wetfrac, rf_simwet = _novelty(rf_cubes, obs_daily, mu, sd, wet_thr)
    rs_full, rs_wet, _, rs_simwet = _novelty(rs_cubes, obs_daily, mu, sd, wet_thr)

    print("\n" + "=" * 66)
    print(f"NOVELTY COMPARISON — {project.name}")
    print(f"  obs wet-window fraction (total >= median): {obs_wetfrac:.1%}  "
          f"(wet_thr={wet_thr:.3f})")
    print("=" * 66)
    hdr = f"{'metric':28s}{'RainForge':>12s}{'resample':>12s}"
    for tag, rf, rs in [("FULL (all windows)", rf_full, rs_full),
                        ("WET-WINDOW (arid-robust)", rf_wet, rs_wet)]:
        print(f"\n-- {tag} --")
        print(hdr)
        print(f"{'  memorization rate':28s}{rf['memorization_rate']:>11.1%}{rs['memorization_rate']:>12.1%}")
        print(f"{'  novelty ratio (sim/obs)':28s}{rf['ratio']:>12.2f}{rs['ratio']:>12.2f}")
        print(f"{'  sim NN median':28s}{rf['sim_nn_median']:>12.3f}{rs['sim_nn_median']:>12.3f}")
        print(f"{'  obs NN median':28s}{rf['obs_nn_median']:>12.3f}{rs['obs_nn_median']:>12.3f}")
        print(f"{'  n windows evaluated':28s}{rf['n_windows']:>12d}{rs['n_windows']:>12d}")

    out = {"project": project.name, "members": args.members, "wet_thr": wet_thr,
           "obs_wet_fraction": obs_wetfrac,
           "rainforge": {"full": rf_full, "wet": rf_wet},
           "resample": {"full": rs_full, "wet": rs_wet}}
    dest = project / "novelty" / "novelty_compare.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\n[saved] {dest}")


if __name__ == "__main__":
    main()
