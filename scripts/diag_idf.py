#!/usr/bin/env python
"""Intensity-Duration-Frequency (IDF) / extreme-value validation.

Compares observed and synthetic rainfall extremes via GEV return levels of
D-hour annual maxima. Extremes are NOT directly fitted by the generator, so this
is an *emergent* validation. Reports whether the observed IDF lies within the
synthetic ensemble band, and saves IDF + return-level figures.

  obs   : ONE GEV per duration, fitted to the annual maxima of every cell and
          every year pooled into a single sample (24 yr x 900 cells). This is a
          domain-pooled IDF, not a per-cell one. The cells of one year are
          spatially dependent, so the pooled sample is much smaller in effect
          than its size; the interval on the observed curve therefore comes from
          a block bootstrap over YEARS, which keeps each year's cells together.
  sim   : two versions are reported.
          (a) like for like: synthetic RECORDS of the observed length, each made
              by drawing n_years members with replacement and pooling them
              exactly as the observations are pooled. Its band is the spread of
              24-year estimates, which is the quantity the observed estimate can
              fairly be set against.
          (b) single-year: the pooled fit on each member alone (1 yr x 900
              cells). A one-year sample contains no year-to-year variability, so
              its upper quantiles sit below those of a multi-year pool, most of
              all where a few wet years dominate the tail. Kept for reference.

The per-member annual maxima are saved, so the fits can be redone with
--from-saved without regenerating anything.

Usage:
  python scripts/diag_idf.py --project projects/baysh_gap12 --members 30
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ensemble_eval as E  # noqa: E402
from rainforge_core.evaluation import annual_maxima, fit_gev, gev_return_levels  # noqa: E402
from scipy.stats import genextreme  # noqa: E402
from rainforge_core.models import ModelConfig, fit_semi_markov  # noqa: E402
from rainforge_core.retrieval import RetrievalConfig, build_retrieval_index  # noqa: E402

DURATIONS = (1, 3, 6, 12, 24, 48)
RPS = (2, 5, 10, 25, 50)


def year_block_ci(maxima, n_years, rps, n_boot=200, seed=0, q=(5, 95)):
    """Interval on the pooled-GEV return levels from a block bootstrap over years.

    ``maxima`` is the pooled (year-major) sample from ``annual_maxima``. Whole
    years are resampled with replacement and every cell of a drawn year travels
    with it, so spatial dependence inside a year is preserved instead of being
    treated as extra independent data. Each refit is warm-started from the
    full-sample estimate. All fits go through ``fit_gev``, which refits until the
    likelihood stops improving (scipy's default search can stop short on pooled
    samples of this size).
    """
    a = np.asarray(maxima, float).reshape(n_years, -1)
    c0, loc0, sc0 = fit_gev(a.ravel())
    rng = np.random.default_rng(seed)
    boot = {T: [] for T in rps}
    for _ in range(n_boot):
        s = a[rng.integers(0, n_years, n_years)].ravel()
        try:
            c, loc, sc = fit_gev(s, start=(c0, loc0, sc0))
        except Exception:
            continue
        if not np.isfinite([c, loc, sc]).all() or sc <= 0:
            continue
        for T in rps:
            boot[T].append(float(genextreme.ppf(1.0 - 1.0 / T, c, loc=loc, scale=sc)))
    return {T: (float(np.percentile(boot[T], q[0])), float(np.percentile(boot[T], q[1])))
            for T in rps}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project", required=True, type=Path)
    ap.add_argument("--members", type=int, default=30)
    ap.add_argument("--year", type=int, default=2020)
    ap.add_argument("--top-k", type=int, default=15)
    ap.add_argument("--strategy", default="nearest")
    ap.add_argument("--boot", type=int, default=200,
                    help="year-block bootstrap replicates for the observed interval")
    ap.add_argument("--from-saved", action="store_true",
                    help="reuse idf/annual_maxima.npz instead of generating members")
    ap.add_argument("--use-members", type=int, default=None,
                    help="with --from-saved: keep only the first K saved members "
                         "(members are seeded by index, so these are the K-member ensemble)")
    ap.add_argument("--tag", default="",
                    help="suffix for the output json, e.g. _n24_refit; figures are skipped")
    args = ap.parse_args()

    project = args.project.resolve()
    obs = E._load_obs(project)
    catalog = E._find_typed_catalog(project)
    event_paths = E._build_event_paths(project)
    model = fit_semi_markov(catalog, ModelConfig(condition_on="month", couple_event_attrs=True))
    index = build_retrieval_index(catalog, RetrievalConfig(features=E.RETRIEVAL_FEATURES))
    start, end = f"{args.year}-01-01", f"{args.year}-12-31T23:00"

    # ── Observed reference IDF (full record, per-cell pooled) ────────────
    obs_am = annual_maxima(obs, DURATIONS, areal=False)
    obs_rl = {d: gev_return_levels(obs_am[d], RPS) for d in DURATIONS}
    n_cells = int(obs.sizes["y"] * obs.sizes["x"])
    n_years = obs_am[DURATIONS[0]].size // n_cells
    print(f"[obs] pooled sample per duration: {n_years} yr x {n_cells} cells; "
          f"year-block bootstrap x{args.boot}", flush=True)
    obs_ci = {d: year_block_ci(obs_am[d], n_years, RPS, n_boot=args.boot, seed=d)
              for d in DURATIONS}

    # ── Synthetic ensemble ───────────────────────────────────────────────
    store = project / "idf" / "annual_maxima.npz"
    store.parent.mkdir(parents=True, exist_ok=True)
    if args.from_saved and store.exists():
        z = np.load(store)
        sim_am = {d: z[f"sim_{d}"][:args.use_members] for d in DURATIONS}
        print(f"[sim] reusing {sim_am[DURATIONS[0]].shape[0]} saved members", flush=True)
    else:
        rows = {d: [] for d in DURATIONS}
        for m in range(args.members):
            cube, _ = E._generate_member(model, index, catalog, event_paths,
                                         start, end, seed=m, top_k=args.top_k,
                                         strategy=args.strategy)
            if cube is None:
                continue
            am = annual_maxima(cube, DURATIONS, areal=False)
            for d in DURATIONS:
                rows[d].append(am[d])
            print(f"  member {m:>2} done", flush=True)
        sim_am = {d: np.vstack(rows[d]) for d in DURATIONS}      # (members, cells)
        np.savez_compressed(
            store, **{f"sim_{d}": sim_am[d] for d in DURATIONS},
            **{f"obs_{d}": np.asarray(obs_am[d]).reshape(n_years, -1) for d in DURATIONS})
        print(f"[data] saved {store}", flush=True)
    n_mem = sim_am[DURATIONS[0]].shape[0]

    # (b) single-year estimates, one per member
    sim_rl = {d: {T: [] for T in RPS} for d in DURATIONS}
    for d in DURATIONS:
        for m in range(n_mem):
            rl = gev_return_levels(sim_am[d][m], RPS)
            for T in RPS:
                sim_rl[d][T].append(rl[T])

    # (a) like for like: synthetic records of the observed length
    sim24 = {d: {T: [] for T in RPS} for d in DURATIONS}
    rng = np.random.default_rng(12345)
    for d in DURATIONS:
        c0, loc0, sc0 = fit_gev(sim_am[d][:n_years].ravel())
        for _ in range(args.boot):
            s = sim_am[d][rng.integers(0, n_mem, n_years)].ravel()
            try:
                c, loc, sc = fit_gev(s, start=(c0, loc0, sc0))
            except Exception:
                continue
            if not np.isfinite([c, loc, sc]).all() or sc <= 0:
                continue
            for T in RPS:
                sim24[d][T].append(float(genextreme.ppf(1.0 - 1.0 / T, c, loc=loc, scale=sc)))
        print(f"  like-for-like {d:>2} h done", flush=True)

    def band(vals):
        v = np.array([x for x in vals if np.isfinite(x)])
        if v.size == 0:
            return (np.nan, np.nan, np.nan)
        return float(np.mean(v)), float(np.percentile(v, 5)), float(np.percentile(v, 95))

    # ── Report ───────────────────────────────────────────────────────────
    print("\n" + "=" * 74)
    print("IDF — return levels of D-hour annual maxima (per-cell, GEV)")
    print("=" * 74)
    in_band, pct_err = [], []
    in24, err24, overlap24 = [], [], []
    for d in DURATIONS:
        for T in RPS:
            o = obs_rl[d][T]
            m24, lo24, hi24 = band(sim24[d][T])
            if np.isfinite([o, m24, lo24, hi24]).all() and o > 0:
                in24.append(bool(lo24 <= o <= hi24))
                err24.append((m24 - o) / o * 100)
                olo, ohi = obs_ci[d][T]
                overlap24.append(bool(lo24 <= ohi and olo <= hi24))
    for d in DURATIONS:
        print(f"\nDuration {d}h:   {'T(yr)':>6}{'obs':>10}{'sim mean':>12}{'sim[5,95]':>20}{'in?':>5}")
        for T in RPS:
            o = obs_rl[d][T]
            mean, lo, hi = band(sim_rl[d][T])
            ok = (lo <= o <= hi) if np.isfinite([o, lo, hi]).all() else None
            in_band.append(bool(ok)) if ok is not None else None
            if np.isfinite([o, mean]).all() and o > 0:
                pct_err.append(abs(mean - o) / o * 100)
            print(f"{'':>13}{T:>6}{o:>10.3f}{mean:>12.3f}{f'[{lo:.2f}, {hi:.2f}]':>20}{str(ok):>5}")

    print("\n" + "-" * 74)
    print(f"obs return level within sim band:  {np.mean(in_band):.0%} of (duration, T) cells")
    print(f"median |sim_mean - obs| / obs:      {np.median(pct_err):.1f}%")
    print("-- like for like (synthetic records of the observed length) --")
    print(f"obs within synthetic {n_years}-yr band:     {np.mean(in24):.0%}")
    print(f"obs and synthetic intervals overlap:  {np.mean(overlap24):.0%}")
    print(f"median |bias|: {np.median(np.abs(err24)):.1f}%   median signed bias: {np.median(err24):+.1f}%")

    # Dump machine-readable IDF data (obs + sim band) for combined figures.
    import json
    out = project / "idf"; out.mkdir(parents=True, exist_ok=True)
    # how often the synthetic mean falls inside the observed interval
    in_obs_ci = [obs_ci[d][T][0] <= band(sim_rl[d][T])[0] <= obs_ci[d][T][1]
                 for d in DURATIONS for T in RPS if d <= 24]
    n_used = n_mem
    print(f"sim mean within obs year-block 5-95% interval: {np.mean(in_obs_ci):.0%} (D<=24h)")
    data = {"durations": list(DURATIONS), "return_periods": list(RPS),
            "n_members": n_used, "n_years_obs": n_years, "n_cells": n_cells,
            "fit": "one GEV per duration on annual maxima pooled over cells and years",
            "obs_ci_method": f"block bootstrap over years, {args.boot} replicates, 5-95%",
            "obs_ci": {str(d): {str(T): list(obs_ci[d][T]) for T in RPS} for d in DURATIONS},
            "sim_mean_in_obs_ci_frac": float(np.mean(in_obs_ci)),
            "sim24": {str(d): {str(T): list(band(sim24[d][T])) for T in RPS} for d in DURATIONS},
            "sim24_method": (f"{args.boot} synthetic records of {n_years} yr, each drawn with "
                             "replacement from the members and pooled like the observations"),
            "in_band_frac_24yr": float(np.mean(in24)),
            "intervals_overlap_frac_24yr": float(np.mean(overlap24)),
            "median_abs_err_pct_24yr": float(np.median(np.abs(err24))),
            "median_signed_err_pct_24yr": float(np.median(err24)),
            "obs": {str(d): {str(T): obs_rl[d][T] for T in RPS} for d in DURATIONS},
            "sim": {str(d): {str(T): list(band(sim_rl[d][T])) for T in RPS} for d in DURATIONS},
            "in_band_frac": float(np.mean(in_band)), "median_pct_err": float(np.median(pct_err))}
    (out / f"idf_data{args.tag}.json").write_text(json.dumps(data, indent=2))
    print(f"[data] saved {out / f'idf_data{args.tag}.json'}")

    if not args.tag:
        _figures(project, obs_rl, sim_rl, band)


def _figures(project, obs_rl, sim_rl, band) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:  # pragma: no cover
        print(f"[figures] matplotlib unavailable ({exc})")
        return
    out = project / "idf"
    out.mkdir(parents=True, exist_ok=True)
    durs = list(DURATIONS)

    # IDF curves: depth vs duration, one line per return period
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    colors = plt.cm.viridis(np.linspace(0, 0.85, len(RPS)))
    for T, col in zip(RPS, colors):
        obs_y = [obs_rl[d][T] for d in durs]
        sim_m = [band(sim_rl[d][T])[0] for d in durs]
        sim_lo = [band(sim_rl[d][T])[1] for d in durs]
        sim_hi = [band(sim_rl[d][T])[2] for d in durs]
        ax.fill_between(durs, sim_lo, sim_hi, color=col, alpha=0.18)
        ax.plot(durs, sim_m, "--", color=col, lw=1.2)
        ax.plot(durs, obs_y, "-o", color=col, lw=1.6, ms=3, label=f"T={T}yr")
    ax.set_xscale("log"); ax.set_xticks(durs); ax.set_xticklabels(durs)
    ax.set_xlabel("duration (h)"); ax.set_ylabel("depth (accum.)")
    ax.set_title("IDF — obs (solid) vs sim band (dashed/shaded)"); ax.legend(fontsize=6)
    fig.tight_layout(); fig.savefig(out / "idf_curves.png", dpi=130); plt.close(fig)

    # Return-level plot for 24 h
    d = 24 if 24 in DURATIONS else durs[-1]
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    obs_y = [obs_rl[d][T] for T in RPS]
    sim_m = [band(sim_rl[d][T])[0] for T in RPS]
    sim_lo = [band(sim_rl[d][T])[1] for T in RPS]
    sim_hi = [band(sim_rl[d][T])[2] for T in RPS]
    ax.fill_between(RPS, sim_lo, sim_hi, alpha=0.25, color="tab:orange", label="sim band")
    ax.plot(RPS, sim_m, "--", color="tab:orange", label="sim mean")
    ax.plot(RPS, obs_y, "-o", color="tab:blue", label="obs")
    ax.set_xscale("log"); ax.set_xticks(RPS); ax.set_xticklabels(RPS)
    ax.set_xlabel("return period (yr)"); ax.set_ylabel(f"{d}-h depth")
    ax.set_title(f"Return levels ({d}-h accumulation)"); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(out / "return_levels_24h.png", dpi=130); plt.close(fig)
    print(f"[figures] saved idf_curves.png, return_levels_24h.png in {out}")


if __name__ == "__main__":
    main()
