#!/usr/bin/env python
"""Diagnose whether the generator is deficient in (1) interannual overdispersion
and (2) multi-day persistence — i.e. whether a hidden-state / regime-switching
upgrade (HSMM) is warranted, or the semi-Markov is adequate.

Compares the full observed record against a synthetic ensemble on:
  A. Annual-total overdispersion  — CV of annual domain-mean precip (obs years
     vs ensemble members) and the variance ratio.
  B. Multi-day persistence        — daily-precip autocorrelation at 1..15-day
     lags (obs vs ensemble mean).
  C. Event-count dispersion       — index of dispersion var/mean of events/year.

Usage:
  python scripts/diag_persistence.py --project projects/baysh_main \
      --members 30 --condition-on month
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ensemble_eval as E  # noqa: E402  reuse generation helpers
from rainforge_core.models import ModelConfig, fit_semi_markov  # noqa: E402
from rainforge_core.retrieval import RetrievalConfig, build_retrieval_index  # noqa: E402


def _daily_series(cube) -> np.ndarray:
    """Daily domain-mean precip series (NaN hours -> 0)."""
    dm = cube.mean(dim=["y", "x"]).to_series().fillna(0.0)
    return dm.resample("D").mean().values


def _acf(x: np.ndarray, max_lag: int) -> list[float]:
    x = np.asarray(x, float)
    x = x - x.mean()
    v = float((x * x).mean())
    if v == 0:
        return [1.0] + [0.0] * max_lag
    return [1.0] + [float((x[:-k] * x[k:]).mean() / v) for k in range(1, max_lag + 1)]


def _cv(x) -> float:
    x = np.asarray(x, float)
    return float(x.std() / x.mean()) if x.mean() != 0 else float("nan")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--project", required=True, type=Path)
    ap.add_argument("--members", type=int, default=30)
    ap.add_argument("--year", type=int, default=2020)
    ap.add_argument("--condition-on", choices=["none", "season", "month"], default="month")
    ap.add_argument("--regime", action="store_true", help="event-level regime (deprecated)")
    ap.add_argument("--daily-regime", action="store_true", help="daily active/quiescent regime")
    ap.add_argument("--top-k", type=int, default=5)
    args = ap.parse_args()

    project = args.project.resolve()
    obs = E._load_obs(project)
    catalog = E._find_typed_catalog(project)
    event_paths = E._build_event_paths(project)
    cond = None if args.condition_on == "none" else args.condition_on
    model = fit_semi_markov(catalog, ModelConfig(
        condition_on=cond, regime_switching=args.regime, daily_regime=args.daily_regime))
    index = build_retrieval_index(catalog, RetrievalConfig(features=E.RETRIEVAL_FEATURES))
    start, end = f"{args.year}-01-01", f"{args.year}-12-31T23:00"

    # ── OBS side ─────────────────────────────────────────────────────────
    dm_obs = obs.mean(dim=["y", "x"]).to_series().fillna(0.0)
    obs_annual = dm_obs.resample("YS").mean().values            # per-year mean intensity
    obs_daily = dm_obs.resample("D").mean().values
    obs_daily_acf = _acf(obs_daily, 15)
    obs_counts = pd.to_datetime(catalog["start_time"]).dt.year.value_counts()
    obs_count_disp = float(obs_counts.var() / obs_counts.mean())

    # ── SIM ensemble ─────────────────────────────────────────────────────
    print(f"[gen] {args.members} members, condition_on={cond} ...", flush=True)
    sim_annual, sim_daily_acfs, sim_counts = [], [], []
    for m in range(args.members):
        cube, sim_cat = E._generate_member(
            model, index, catalog, event_paths, start, end, seed=m, top_k=args.top_k)
        if cube is None:
            continue
        d = _daily_series(cube)
        sim_annual.append(float(np.mean(cube.mean(dim=["y", "x"]).values)))
        sim_daily_acfs.append(_acf(d, 15))
        sim_counts.append(len(sim_cat))
        print(f"  member {m:>2}: events={len(sim_cat)}", flush=True)
    sim_daily_acf = np.nanmean(np.array(sim_daily_acfs), axis=0)
    sim_count_disp = float(np.var(sim_counts) / np.mean(sim_counts))

    # ── Report ───────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("A. INTERANNUAL OVERDISPERSION (annual mean intensity)")
    print("=" * 60)
    print(f"  obs : n={len(obs_annual)}  mean={np.mean(obs_annual):.4f}  "
          f"std={np.std(obs_annual):.4f}  CV={_cv(obs_annual):.3f}")
    print(f"  sim : n={len(sim_annual)}  mean={np.mean(sim_annual):.4f}  "
          f"std={np.std(sim_annual):.4f}  CV={_cv(sim_annual):.3f}")
    vr = np.var(sim_annual) / np.var(obs_annual) if np.var(obs_annual) > 0 else float("nan")
    print(f"  --> variance ratio sim/obs = {vr:.2f}   "
          f"(<1 = sim underdispersed: years too similar -> regime/HSMM helps)")

    print("\n" + "=" * 60)
    print("B. MULTI-DAY PERSISTENCE (daily-precip autocorrelation)")
    print("=" * 60)
    print(f"  {'lag(d)':>7}{'obs':>9}{'sim':>9}{'diff':>9}")
    for k in [1, 2, 3, 4, 5, 7, 10, 14]:
        print(f"  {k:>7}{obs_daily_acf[k]:>9.3f}{sim_daily_acf[k]:>9.3f}"
              f"{sim_daily_acf[k]-obs_daily_acf[k]:>9.3f}")
    e_obs = sum(obs_daily_acf[1:11]); e_sim = float(sum(sim_daily_acf[1:11]))
    print(f"  integrated 1-10d:  obs={e_obs:.2f}  sim={e_sim:.2f}  "
          f"ratio={e_sim/e_obs:.2f}  (<1 = sim less persistent)")

    print("\n" + "=" * 60)
    print("C. EVENT-COUNT DISPERSION (index var/mean of events per year)")
    print("=" * 60)
    print(f"  obs D={obs_count_disp:.2f}   sim D={sim_count_disp:.2f}   "
          f"(D>1 = clustered/overdispersed; Poisson=1)")

    print("\nVERDICT GUIDE:")
    print("  - If A variance-ratio << 1 AND/OR B ratio << 1 -> genuine deficiency,")
    print("    HSMM / regime-switching is justified.")
    print("  - If both ~1 -> semi-Markov adequate; spend effort on conditioning")
    print("    fixes (diurnal coupling) and baselines instead.")


if __name__ == "__main__":
    main()
