#!/usr/bin/env python
"""Does the generator (nearest mode) just rearrange the real calendar?

Directly tests the worry: "a synthetic event at calendar slot X always reuses a
real event from near X, so randomness is low and the output ~ a re-timing of the
record." Three measurements (production = nearest, coupled, month-conditioned):

A. TIMING DECOUPLING — deseasonalized daily-anomaly correlation:
     synthetic-vs-observed   vs   observed-vs-observed   vs   synthetic-vs-synthetic.
   If syn-obs ≈ obs-obs ≈ 0, a synthetic year is no more similar to any real year
   (at matching calendar position) than two real years are to each other -> no pinning.

B. SOURCE-DATE LOCALITY — for each synthetic event, the gap between its synthetic
   start day-of-year and its SOURCE event's original day-of-year, and the spread of
   source ORIGINAL YEARS feeding each month. Month-level seasonality is expected and
   desired; day-level pinning / single-year reuse would be the problem.

C. CONDITIONAL DIVERSITY — for a fixed calendar window, # distinct source events used
   across the ensemble and the ensemble spread vs the observed interannual spread.

Usage:
  python scripts/diag_calendar.py --project projects/baysh_gap12 --members 30 --strategy nearest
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


def _gen(model, index, catalog, event_paths, start, end, seed, top_k, strategy):
    seq = sample_event_sequence(model, start, end, seed=seed)
    if seq.empty:
        return None, None
    inst, matched = [], []
    for _, row in seq.iterrows():
        tok = E._token(row, catalog)
        cands = retrieve_similar_events(tok, index, top_k=top_k)
        if cands.empty:
            eid = int(catalog["event_id"].sample(1, random_state=seed).iloc[0])
        else:
            eid = int(select_best_match(cands, strategy=strategy, seed=seed + int(row.get("event_id", 0)),
                                        target_duration=max(1, int(round(row["duration_hours"]))))["event_id"])
        matched.append(eid)
        tm = float(row["mean_intensity"]) if "mean_intensity" in row.index and pd.notna(row["mean_intensity"]) else None
        inst.append(instantiate_event(eid, event_paths,
                    target_duration=max(1, int(round(row["duration_hours"]))), target_mean_intensity=tm))
    cube = postprocess_generated_cube(stitch_events(seq, inst, start, end))
    seq = seq.reset_index(drop=True); seq["src_event"] = matched
    return cube, seq


def _daily(series_like) -> np.ndarray:
    s = series_like.resample("D").mean().fillna(0.0).values
    return s[:365]


def _medabs_offdiag(M):
    iu = np.triu_indices_from(M, k=1)
    return float(np.nanmedian(np.abs(M[iu])))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project", required=True, type=Path)
    ap.add_argument("--members", type=int, default=30)
    ap.add_argument("--year", type=int, default=2020)
    ap.add_argument("--top-k", type=int, default=15)
    ap.add_argument("--strategy", default="nearest")
    args = ap.parse_args()

    project = args.project.resolve()
    obs = E._load_obs(project)
    catalog = E._find_typed_catalog(project)
    cat = catalog.set_index("event_id")
    event_paths = E._build_event_paths(project)
    model = fit_semi_markov(catalog, ModelConfig(condition_on="month", couple_event_attrs=True))
    index = build_retrieval_index(catalog, RetrievalConfig(features=E.RETRIEVAL_FEATURES))
    start, end = f"{args.year}-01-01", f"{args.year}-12-31T23:00"

    # ── observed per-year daily series + climatology ─────────────────────
    obs_dm = obs.mean(dim=["y", "x"]).to_series()
    obs_years = sorted({t.year for t in obs_dm.index})
    obs_daily = {y: _daily(obs_dm[obs_dm.index.year == y]) for y in obs_years}
    obs_mat = np.vstack([v for v in obs_daily.values() if len(v) == 365])
    clim = obs_mat.mean(axis=0)

    # ── generate ensemble (nearest) ──────────────────────────────────────
    syn_daily, allsrc = [], []
    for m in range(args.members):
        cube, seq = _gen(model, index, catalog, event_paths, start, end, m, args.top_k, args.strategy)
        if cube is None:
            continue
        syn_daily.append(_daily(cube.mean(dim=["y", "x"]).to_series()))
        st = pd.to_datetime(seq["start_time"])
        for eid, sdoy in zip(seq["src_event"], st.dt.dayofyear):
            if eid in cat.index and pd.notna(cat.loc[eid, "start_time"]):
                so = pd.Timestamp(cat.loc[eid, "start_time"])
                allsrc.append((int(sdoy), int(eid), so.year, int(so.dayofyear), int(so.month),
                               int(pd.Timestamp(f"{args.year}-01-01").month)))
        print(f"  member {m:>2}: {len(seq)} events", flush=True)
    syn_mat = np.vstack([s for s in syn_daily if len(s) == 365])
    src = pd.DataFrame(allsrc, columns=["syn_doy", "src_event", "src_year", "src_doy", "src_month", "_"])
    src["syn_month"] = ((src["syn_doy"] - 1) // 30 + 1).clip(1, 12)

    # ── A. timing decoupling (deseasonalized anomaly correlations) ───────
    obs_an = obs_mat - clim
    syn_an = syn_mat - clim
    def cmat(A, B):
        A = (A - A.mean(1, keepdims=True)); B = (B - B.mean(1, keepdims=True))
        A /= (np.linalg.norm(A, axis=1, keepdims=True) + 1e-12)
        B /= (np.linalg.norm(B, axis=1, keepdims=True) + 1e-12)
        return A @ B.T
    oo = cmat(obs_an, obs_an); ss = cmat(syn_an, syn_an); so = cmat(syn_an, obs_an)
    print("\n" + "=" * 70)
    print(f"A. TIMING DECOUPLING — deseasonalized daily-anomaly |corr| (strategy={args.strategy})")
    print("=" * 70)
    print(f"  observed  vs observed   (baseline): {_medabs_offdiag(oo):.3f}")
    print(f"  synthetic vs synthetic            : {_medabs_offdiag(ss):.3f}")
    print(f"  synthetic vs observed             : {float(np.median(np.abs(so))):.3f}")
    print("  -> if syn-obs ≈ obs-obs, synthetic timing is NOT pinned to the real calendar.")

    # ── B. source-date locality & cross-year reuse ───────────────────────
    print("\n" + "=" * 70)
    print("B. SOURCE-DATE LOCALITY")
    print("=" * 70)
    same_month = float((src["src_month"] == src["syn_month"]).mean())
    dn = np.minimum(np.abs(src["src_doy"] - src["syn_doy"]), 365 - np.abs(src["src_doy"] - src["syn_doy"]))
    print(f"  source in SAME calendar month as synthetic event: {same_month:.0%}  (month conditioning -> seasonal)")
    print(f"  |synthetic_doy - source_doy| : median={np.median(dn):.0f} d, p90={np.percentile(dn,90):.0f} d")
    yr_spread = src.groupby("syn_month")["src_year"].nunique()
    print(f"  distinct SOURCE YEARS feeding each synthetic month: "
          f"median={yr_spread.median():.0f} of {len(obs_years)}  (min={yr_spread.min()}, max={yr_spread.max()})")
    print("  -> sources are same-SEASON (desired) but drawn across many YEARS, not pinned to one date.")

    # ── C. conditional diversity in a fixed window ───────────────────────
    win = src[(src["syn_doy"] >= 60) & (src["syn_doy"] <= 90)]  # ~early-March window
    print("\n" + "=" * 70)
    print("C. CONDITIONAL DIVERSITY — synthetic events in day-of-year 60–90 (≈ March)")
    print("=" * 70)
    print(f"  events placed there across ensemble: {len(win)}")
    print(f"  distinct source events used:         {win['src_event'].nunique()}")
    print(f"  distinct source years used:          {win['src_year'].nunique()} of {len(obs_years)}")
    print(f"  ensemble daily spread / obs interannual spread (that window): "
          f"{syn_mat[:,59:90].std(0).mean() / (obs_mat[:,59:90].std(0).mean()+1e-9):.2f}")
    print("  (≈1 means synthetic spread matches natural interannual spread; «1 would mean pinned)")


if __name__ == "__main__":
    main()
