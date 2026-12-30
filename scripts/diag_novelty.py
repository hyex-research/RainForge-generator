#!/usr/bin/env python
"""Novelty / diversity diagnostics — is the generator producing genuinely new
recombinations, or merely replaying the observed record?

A. Analog reuse        — fraction of the event library used and how evenly
                         (normalized entropy). Low coverage / low entropy => the
                         same few events are replayed.
B. Sequence novelty    — nearest-neighbour (NN) distance from each synthetic
   (memorization test)   multi-day window to the closest *observed* window, vs
                         the observed *internal* NN distance. If synthetic NN ≈
                         observed-internal NN, synthetic windows are as novel as
                         natural year-to-year variability. If synthetic NN ≈ 0,
                         the generator is copying observed stretches verbatim.
C. Inter-member spread — how different the ensemble members are from each other
                         (deseasonalized daily-series correlation).

Outputs a console summary plus figures under <project>/novelty/.

Usage:
  python scripts/diag_novelty.py --project projects/baysh_gap12 --members 30
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ensemble_eval as E  # noqa: E402
from rainforge_core.generation import (  # noqa: E402
    instantiate_event, postprocess_generated_cube, stitch_events)
from rainforge_core.models import ModelConfig, fit_semi_markov, sample_event_sequence  # noqa: E402
from rainforge_core.retrieval import (  # noqa: E402
    RetrievalConfig, build_retrieval_index, retrieve_similar_events, select_best_match)

WIN = 30  # window length (days) for the novelty NN test


def _generate(model, index, catalog, event_paths, start, end, seed, top_k, strategy):
    seq = sample_event_sequence(model, start, end, seed=seed)
    if seq.empty:
        return None, []
    inst, matched = [], []
    for _, row in seq.iterrows():
        tok = E._token(row, catalog)
        cands = retrieve_similar_events(tok, index, top_k=top_k)
        if cands.empty:
            eid = int(catalog["event_id"].sample(1, random_state=seed).iloc[0])
        else:
            eid = int(select_best_match(cands, strategy=strategy,
                                        seed=seed + int(row.get("event_id", 0)),
                                        target_duration=max(1, int(round(row["duration_hours"]))))["event_id"])
        matched.append(eid)
        tm = (float(row["mean_intensity"])
              if "mean_intensity" in row.index and pd.notna(row["mean_intensity"]) else None)
        inst.append(instantiate_event(
            eid, event_paths, target_duration=max(1, int(round(row["duration_hours"]))),
            target_mean_intensity=tm))
    cube = postprocess_generated_cube(stitch_events(seq, inst, start, end))
    return cube, matched


def _daily(cube) -> np.ndarray:
    return cube.mean(dim=["y", "x"]).to_series().fillna(0.0).resample("D").mean().values


def _windows(series: np.ndarray, w: int) -> np.ndarray:
    n = (len(series) // w) * w
    return series[:n].reshape(-1, w)            # non-overlapping windows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project", required=True, type=Path)
    ap.add_argument("--members", type=int, default=30)
    ap.add_argument("--year", type=int, default=2020)
    ap.add_argument("--top-k", type=int, default=15)
    ap.add_argument("--strategy", default="nearest",
                    choices=["nearest", "weighted_random", "diverse", "diverse_durmatch"])
    args = ap.parse_args()

    project = args.project.resolve()
    obs = E._load_obs(project)
    catalog = E._find_typed_catalog(project)
    event_paths = E._build_event_paths(project)
    model = fit_semi_markov(catalog, ModelConfig(condition_on="month", couple_event_attrs=True))
    index = build_retrieval_index(catalog, RetrievalConfig(features=E.RETRIEVAL_FEATURES))
    start, end = f"{args.year}-01-01", f"{args.year}-12-31T23:00"

    cubes, matched_all = [], []
    for m in range(args.members):
        cube, matched = _generate(model, index, catalog, event_paths, start, end,
                                  m, args.top_k, args.strategy)
        if cube is None:
            continue
        cubes.append(cube)
        matched_all.append(matched)
        print(f"  member {m:>2}: {len(matched)} events", flush=True)

    # ── A. Analog reuse ──────────────────────────────────────────────────
    lib = len(catalog)
    flat = [e for mm in matched_all for e in mm]
    counts = pd.Series(flat).value_counts()
    uniq = len(counts)
    p = counts.values / counts.values.sum()
    ent = float(-(p * np.log(p)).sum() / np.log(uniq)) if uniq > 1 else 0.0
    per_member_cov = np.mean([len(set(mm)) / lib for mm in matched_all])
    print("\n" + "=" * 60)
    print("A. ANALOG REUSE")
    print("=" * 60)
    print(f"  library size:                 {lib}")
    print(f"  distinct events used (ens.):  {uniq}  ({uniq/lib:.1%} of library)")
    print(f"  per-member coverage:          {per_member_cov:.1%}")
    print(f"  reuse entropy (1=even):       {ent:.3f}")
    print(f"  most-reused event count:      {int(counts.iloc[0])}  "
          f"(of {len(flat)} placements)")

    # ── B. Sequence novelty (memorization test) ──────────────────────────
    from scipy.spatial.distance import cdist
    obs_daily = _daily(obs)
    mu, sd = obs_daily.mean(), obs_daily.std() + 1e-9
    obs_W = _windows((obs_daily - mu) / sd, WIN)
    D_oo = cdist(obs_W, obs_W)
    np.fill_diagonal(D_oo, np.inf)
    nn_oo = D_oo.min(axis=1) / np.sqrt(WIN)             # per-day RMS distance
    sim_W = np.vstack([_windows((_daily(c) - mu) / sd, WIN) for c in cubes])
    nn_so = cdist(sim_W, obs_W).min(axis=1) / np.sqrt(WIN)
    thr = np.percentile(nn_oo, 1)
    mem_rate = float((nn_so < thr).mean())
    print("\n" + "=" * 60)
    print(f"B. SEQUENCE NOVELTY ({WIN}-day windows, NN distance, per-day RMS z)")
    print("=" * 60)
    print(f"  observed internal NN:  median={np.median(nn_oo):.3f}  "
          f"p5={np.percentile(nn_oo,5):.3f}")
    print(f"  synthetic -> obs   NN:  median={np.median(nn_so):.3f}  "
          f"p5={np.percentile(nn_so,5):.3f}")
    print(f"  ratio median(sim)/median(obs) = {np.median(nn_so)/np.median(nn_oo):.2f} "
          "(≈1 = as novel as natural variability; «1 = copying)")
    print(f"  memorization rate (sim NN < obs p1): {mem_rate:.1%}")

    # ── C. Inter-member spread (deseasonalized) ──────────────────────────
    sd_series = [_daily(c) for c in cubes]
    L = min(len(s) for s in sd_series)
    M = np.array([s[:L] for s in sd_series])
    clim = M.mean(axis=0)                               # ensemble daily climatology
    anom = M - clim                                     # deseasonalized anomalies
    C = np.corrcoef(anom)
    iu = np.triu_indices(len(C), k=1)
    print("\n" + "=" * 60)
    print("C. INTER-MEMBER SPREAD (deseasonalized daily anomaly correlation)")
    print("=" * 60)
    print(f"  mean pairwise corr: {float(C[iu].mean()):+.3f}  "
          "(≈0 = members are independent recombinations)")

    _figures(project, nn_oo, nn_so, counts, lib, sd_series, obs_daily, args.year)

    print("\nVERDICT GUIDE:")
    print("  Good (novel): B ratio ≈ 1, low memorization rate, broad A coverage,")
    print("                C correlation ≈ 0.")
    print("  Bad (copying): B ratio « 1, high memorization rate, few events reused.")


def _figures(project, nn_oo, nn_so, counts, lib, sd_series, obs_daily, year) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:  # pragma: no cover
        print(f"[figures] matplotlib unavailable ({exc})")
        return
    out = project / "novelty"
    out.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(5, 3.4))
    bins = np.linspace(0, max(nn_oo.max(), nn_so.max()), 40)
    ax.hist(nn_oo, bins=bins, alpha=0.6, density=True, label="obs internal NN", color="tab:blue")
    ax.hist(nn_so, bins=bins, alpha=0.6, density=True, label="synthetic→obs NN", color="tab:orange")
    ax.set_xlabel("nearest-neighbour distance (per-day RMS, z)"); ax.set_ylabel("density")
    ax.set_title("Sequence novelty (memorization test)"); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(out / "novelty_nn.png", dpi=130); plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 3.4))
    ax.plot(np.arange(1, len(counts) + 1), counts.values, color="tab:green")
    ax.set_xlabel(f"event rank (of {lib} in library)"); ax.set_ylabel("times reused")
    ax.set_title(f"Analog reuse — {len(counts)}/{lib} events used"); ax.set_yscale("log")
    fig.tight_layout(); fig.savefig(out / "reuse.png", dpi=130); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 3.4))
    for s in sd_series[:6]:
        ax.plot(s, lw=0.7, alpha=0.7)
    ax.set_xlabel("day of year"); ax.set_ylabel("domain-mean precip")
    ax.set_title(f"6 synthetic realizations of year {year} (diversity)")
    fig.tight_layout(); fig.savefig(out / "member_traces.png", dpi=130); plt.close(fig)
    print(f"[figures] saved novelty_nn.png, reuse.png, member_traces.png in {out}")


if __name__ == "__main__":
    main()
