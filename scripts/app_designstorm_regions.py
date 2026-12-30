#!/usr/bin/env python
"""Design-rainfall application (three-region, at-a-point) with ensemble uncertainty.

Unlike the areal (domain-mean) design quantity — which the generator under-estimates over a large
domain (RESULTS_LOG §9.12) — we use the *at-a-point* design depth: for each year, the spatial mean
of the per-cell D-hour annual maxima (each cell's own annual maximum, occurring at its own time).
This is the location-scale design rainfall, which the generator reproduces (per-cell IDF, §5.4).

For each region we compare a 24-year observed record with an N-year synthetic ensemble:
  * agreement of Gumbel return levels where the record can check them,
  * confidence-interval narrowing (bootstrap over years: 24 vs N years), and
  * empirical extrapolation to return periods beyond the record.

Writes <project>/designstorm/design_pointwise.json and a combined figure
paper/figures/fig_regions_design.{pdf,png}.

Usage:  python scripts/app_designstorm_regions.py --years 100
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Sized for \textwidth (6.5 in): a wider canvas is scaled down by LaTeX and the
# type goes with it.
plt.rcParams.update({
    "font.size": 8.5, "axes.titlesize": 9.0, "axes.labelsize": 8.5,
    "legend.fontsize": 8.0, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
})

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ensemble_eval as E  # noqa: E402
from rainforge_core.evaluation.extremes import (  # noqa: E402
    _rolling_window_max, gev_return_levels as RL_GEV, gumbel_return_levels as RL,
)
from rainforge_core.models import ModelConfig, fit_semi_markov  # noqa: E402
from rainforge_core.retrieval import RetrievalConfig, build_retrieval_index  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
# v3 is the live paper; paper/figures/ (v1) and paper/v2/figures/ are frozen archives.
OUT = ROOT / "paper/v3/figures"
REGIONS = {"Amazon": "amazon_gap12", "Saudi": "saudi_v3", "Europe": "europe_v3"}
# Display names for titles: place names are proper nouns and the paper says
# "Saudi Arabia", so the figure must too.
DISPLAY = {"Amazon": "Amazon", "Saudi": "Saudi Arabia", "Europe": "Europe"}
RPS = (2, 5, 10, 25, 50, 100)
DUR = 24  # headline design duration (h)


def _panel(ax, letter, title, fontsize=9.0):
    """Bold panel letter and title as one left-aligned string above the axes."""
    ax.set_title(rf"$\bf{{{letter}}}$  {title}", loc="left", fontsize=fontsize)


def _bold(text):
    """Mathtext bold for a place name, so it matches the bold panel letter."""
    return r"$\bf{" + text.replace(" ", r"\ ") + "}$"


def _pointwise_annual_maxima(da: xr.DataArray, d: int) -> np.ndarray:
    """One value per year: spatial mean of per-cell d-hour annual maxima."""
    times = pd.to_datetime(da["time"].values)
    years = times.year.to_numpy()
    vals = np.nan_to_num(da.values, nan=0.0)              # (T, Y, X)
    out = []
    for y in np.unique(years):
        vy = vals[years == y]
        if vy.shape[0] < d:
            continue
        cell_max = _rolling_window_max(vy, d)             # (Y, X) per-cell annual max
        out.append(float(cell_max.mean()))                # spatial mean -> at-a-point depth
    return np.asarray(out)


def _gumbel_ci(maxima, rps, n_boot=500, seed=0, fit=None):
    """Return levels with a bootstrap interval. ``fit`` defaults to Gumbel; pass
    the GEV fitter to repeat the analysis with a free shape parameter."""
    fit = fit or RL
    m = np.asarray(maxima, float); m = m[np.isfinite(m)]
    rng = np.random.default_rng(seed)
    pt = fit(m, rps)
    boot = {T: [] for T in rps}
    for _ in range(n_boot):
        r = fit(rng.choice(m, size=len(m), replace=True), rps)
        for T in rps:
            boot[T].append(r[T])
    return {T: (pt[T], float(np.nanpercentile(boot[T], 2.5)),
               float(np.nanpercentile(boot[T], 97.5))) for T in rps}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--years", type=int, default=100)
    ap.add_argument("--gen-year", type=int, default=2020)
    ap.add_argument("--top-k", type=int, default=15)
    ap.add_argument("--replot", action="store_true",
                    help="skip generation and redraw the figure from the saved "
                         "design_pointwise.json of each project (the numbers the "
                         "paper reports), so figure edits cost nothing to re-run")
    args = ap.parse_args()

    if args.replot:
        results = {}
        for region, proj in REGIONS.items():
            d = json.loads((ROOT / "projects" / proj / "designstorm"
                            / "design_pointwise.json").read_text())
            # json turns the integer return periods into string keys
            d["obs"] = {int(k): v for k, v in d["obs"].items()}
            d["sim"] = {int(k): v for k, v in d["sim"].items()}
            results[region] = d
        _figure(results)
        return

    results = {}
    for region, proj in REGIONS.items():
        project = (ROOT / "projects" / proj).resolve()
        obs = E._load_obs(project)
        catalog = E._find_typed_catalog(project)
        event_paths = E._build_event_paths(project)
        model = fit_semi_markov(catalog, ModelConfig(condition_on="month", couple_event_attrs=True))
        index = build_retrieval_index(catalog, RetrievalConfig(features=E.RETRIEVAL_FEATURES))
        start, end = f"{args.gen_year}-01-01", f"{args.gen_year}-12-31T23:00"

        obs_am = _pointwise_annual_maxima(obs, DUR)
        n_obs = len(obs_am)
        sim_am = []
        for m in range(args.years):
            cube, _ = E._generate_member(model, index, catalog, event_paths,
                                         start, end, seed=m, top_k=args.top_k)
            if cube is not None:
                sim_am.append(_pointwise_annual_maxima(cube, DUR)[0])
        sim_am = np.asarray(sim_am); n_sim = len(sim_am)

        obs_ci = _gumbel_ci(obs_am, RPS, seed=1)
        sim_ci = _gumbel_ci(sim_am, RPS, seed=2)
        # Sensitivity: the same analysis with a GEV (free shape). With one value
        # per year the observed sample has 24 points, too few to pin the shape,
        # which is the reason the headline uses Gumbel.
        obs_gev = _gumbel_ci(obs_am, RPS, seed=1, fit=RL_GEV)
        sim_gev = _gumbel_ci(sim_am, RPS, seed=2, fit=RL_GEV)
        gev_shape = {"obs": (RL_GEV(obs_am, RPS)["params"] or [None])[0],
                     "sim": (RL_GEV(sim_am, RPS)["params"] or [None])[0]}
        # CI-width ratio (obs/gen) and agreement where checkable (T <= record length)
        ratios, agree = [], []
        for T in RPS:
            ow = obs_ci[T][2] - obs_ci[T][1]; sw = sim_ci[T][2] - sim_ci[T][1]
            if sw > 0:
                ratios.append(ow / sw)
            if T <= n_obs:
                op, sp = obs_ci[T][0], sim_ci[T][0]
                if op > 0:
                    agree.append(abs(sp - op) / op * 100)
        results[region] = {"n_obs": n_obs, "n_sim": n_sim,
                           "obs": {T: obs_ci[T] for T in RPS},
                           "sim": {T: sim_ci[T] for T in RPS},
                           "ci_shrink_median": float(np.nanmedian(ratios)),
                           "agree_pct_median": float(np.nanmedian(agree)) if agree else None,
                           "gev": {"obs": {T: obs_gev[T] for T in RPS},
                                   "sim": {T: sim_gev[T] for T in RPS},
                                   "shape": gev_shape},
                           "obs_am": obs_am.tolist(), "sim_am": sim_am.tolist()}
        print(f"{region}: {n_obs}-yr obs vs {n_sim}-yr gen | "
              f"agree(T<= {n_obs}yr) median {results[region]['agree_pct_median']:.1f}% | "
              f"CI shrink median {results[region]['ci_shrink_median']:.1f}x", flush=True)
        (project / "designstorm").mkdir(parents=True, exist_ok=True)
        # The samples are saved too: leaving them out meant any later question
        # about the fit needed the 100 synthetic years regenerated.
        (project / "designstorm" / "design_pointwise.json").write_text(
            json.dumps(results[region], indent=2, default=str))

    _figure(results)


def _figure(results: dict) -> None:
    """Return level vs T, observed (wide CI) against generator (narrow CI)."""
    OUT.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(8.6, 3.7))
    for j, (ax, region) in enumerate(zip(axes, REGIONS)):
        r = results[region]
        T = np.array(RPS, float)
        op = np.array([r["obs"][t][0] for t in RPS]); olo = np.array([r["obs"][t][1] for t in RPS]); ohi = np.array([r["obs"][t][2] for t in RPS])
        sp = np.array([r["sim"][t][0] for t in RPS]); slo = np.array([r["sim"][t][1] for t in RPS]); shi = np.array([r["sim"][t][2] for t in RPS])
        ax.fill_between(T, olo, ohi, color="tab:blue", alpha=0.18,
                        label=f"Observed 95% CI ({r['n_obs']} yr)")
        ax.plot(T, op, color="tab:blue", lw=2, marker="o", ms=4, label="Observed")
        ax.fill_between(T, slo, shi, color="tab:orange", alpha=0.30,
                        label=f"Generator 95% CI ({r['n_sim']} yr)")
        ax.plot(T, sp, color="tab:orange", lw=1.6, ls="--", marker="s", ms=3.5,
                label="Generator")
        ax.axvline(r["n_obs"], color="0.5", ls=":", lw=1, label="Observed record length")
        ax.set_xscale("log"); ax.set_xticks(RPS); ax.set_xticklabels(RPS)
        ax.set_xlabel("Return period (yr)")
        _panel(ax, "abc"[j], _bold(DISPLAY[region]))
        ax.grid(ls=":", alpha=0.4, which="both")
    axes[0].set_ylabel(f"{DUR}-h at-a-point design depth (mm)")
    # legend below the panels: inside the axes it sat over the observed CI band
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, -0.05))
    fig.suptitle(f"Design rainfall ({DUR} h, at-a-point): a {results['Amazon']['n_obs']}-yr record "
                 f"against a {results['Amazon']['n_sim']}-yr synthetic ensemble", fontsize=10.5)
    fig.tight_layout(rect=(0, 0.03, 1, 0.93))
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"fig_regions_design.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[fig] fig_regions_design.pdf + .png")


if __name__ == "__main__":
    main()
