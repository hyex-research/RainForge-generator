#!/usr/bin/env python
"""Validation of the upper-tail rule and the transposition: diversity gained, fidelity kept.

For each paper region the production evaluation (scripts/ensemble_eval.py, the
same script and settings as the paper's 100-member ensembles) is run in three
modes on the ADOPTED project:

  baseline  tail rule off,  transposition off      (the published generator)
  tail      tail rule on,   transposition "tail"   (large tokens: pool analog + shift)
  all       tail rule on,   transposition "all"    (every token shifted; tail as above)

and the per-run ``instantiation`` block of ensemble_metrics.json gives what the
reviewers asked to see reported: how many distinct observed storms the large
synthetic storms come from (and the effective number), whether any token reused
its own source, how far storms were moved, and the centroid spread. The usual
skill scores and the extremes block show whether the magnitude distributions
stayed where they were.

Writes projects/exp_tail_diversity.json and paper/v3/figures/fig_regions_tail.{pdf,png}.

Usage:
    python scripts/exp_tail_diversity.py --members 100            # run + figure (parallel)
    python scripts/exp_tail_diversity.py --replot                 # figure from saved runs
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import paper_regions as PR  # noqa: E402

MODES = {
    "baseline": ["--no-tail-rule", "--transpose", "off"],
    "tail": ["--tail-rule", "--transpose", "tail"],
    "all": ["--tail-rule", "--transpose", "all"],
}
TAIL_FLAGS: list[str] = []
"""Extra ensemble_eval flags appended to every tail-rule mode (set from the CLI)."""
SCORES = [("wet_fraction_pbias_pct", "Wet-fraction bias (%)"),
          ("hourly_intensity_ks", "Hourly intensity KS"),
          ("event_volume_ks", "Event volume KS"),
          ("variogram_rmse", "Variogram RMSE"),
          ("centroid_displacement_ks", "Centroid displ. KS"),
          ("diurnal_occurrence_rmse", "Diurnal RMSE")]
OUT = ROOT / "paper/v3/figures"


def out_name(mode: str, members: int) -> str:
    return f"tail_{mode}_n{members}"


def run_all(members: int, year: int, parallel: bool, regions=None) -> None:
    procs = []
    for region in (regions or PR.REGIONS):
        project = PR.require_adopted(PR.project_dir(region), region)
        for mode, flags in MODES.items():
            cmd = [sys.executable, str(ROOT / "scripts/ensemble_eval.py"),
                   "--project", str(project), "--members", str(members), "--year", str(year),
                   "--condition-on", "month", "--top-k", "15", "--strategy", "nearest",
                   "--out-name", out_name(mode, members), "--no-figures", *flags,
                   *(TAIL_FLAGS if "--tail-rule" in flags else [])]
            log = project / "evaluation" / f"{out_name(mode, members)}.log"
            log.parent.mkdir(parents=True, exist_ok=True)
            print(f"[run] {region}/{mode} -> {log}", flush=True)
            fh = open(log, "w")
            env = dict(os.environ, OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2",
                       MKL_NUM_THREADS="2")
            pr = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, cwd=str(ROOT), env=env)
            procs.append((region, mode, pr, fh))
            if not parallel:
                pr.wait(); fh.close()
    for region, mode, pr, fh in procs:
        rc = pr.wait(); fh.close()
        print(f"[done] {region}/{mode}: exit {rc}", flush=True)
        if rc != 0:
            raise SystemExit(f"{region}/{mode} failed; see its log")


def collect(members: int) -> dict:
    out = {}
    for region in PR.REGIONS:
        project = PR.project_dir(region)
        out[region] = {"project": project.name}
        for mode in MODES:
            path = project / "evaluation" / out_name(mode, members) / "ensemble_metrics.json"
            if not path.exists():
                print(f"[collect] missing {path}; skipped")
                continue
            d = json.loads(path.read_text())
            inst = d.get("instantiation", {})
            scores = d.get("skill_scores", d.get("scores", {}))
            dm = d["extremes"]["duration_maxima"]
            areal_ratio = float(dm["sim_band"]["mean"][-1] / dm["obs_year_band"]["mean"][-1])
            src = inst.get("sources", {})
            out[region][mode] = {
                "n_tokens": inst.get("transform", {}).get("n_tokens"),
                "tail": inst.get("tail"),
                "sources_large": src.get("large"),
                "sources_tail": src.get("tail"), "sources_all": src.get("all"),
                "shift": inst.get("shift"),
                "augmentation": inst.get("augmentation"),
                "transform": {k: inst.get("transform", {}).get(k) for k in
                              ("frac_identity_transform", "alpha_frac_within_1pct")},
                "areal_ratio_24h": areal_ratio,
                "scores": {k: _score(scores, k) for k, _ in SCORES},
                "instantiator": d.get("instantiator"),
            }
    return out


def _score(scores: dict, key: str):
    v = scores.get(key)
    if isinstance(v, dict):
        v = v.get("value", v.get("mean"))
    return None if v is None else float(v)


def _figure(res: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8.0, "axes.titlesize": 8.5, "axes.labelsize": 8.0,
                         "legend.fontsize": 7.0, "xtick.labelsize": 7.0, "ytick.labelsize": 7.0})
    regions = list(PR.REGIONS)
    modes = list(MODES)
    colors = {"baseline": "0.55", "tail": "tab:orange", "all": "tab:red"}
    fig, axes = plt.subplots(2, 3, figsize=(8.6, 5.2))
    axes = axes.ravel()
    w = 0.26
    x = np.arange(len(regions))

    def bars(ax, getter, title, letter, ylabel):
        for j, mode in enumerate(modes):
            vals = [getter(res[r][mode]) for r in regions]
            vals = [np.nan if v is None else v for v in vals]
            ax.bar(x + (j - 1) * w, vals, w, color=colors[mode], label=mode)
        ax.set_xticks(x); ax.set_xticklabels([PR.DISPLAY[r] for r in regions])
        ax.set_title(rf"$\bf{{{letter}}}$  {title}", loc="left")
        ax.set_ylabel(ylabel); ax.grid(axis="y", ls=":", alpha=0.4)

    def large(m):
        return m.get("sources_large") or {}

    bars(axes[0], lambda m: large(m).get("n_distinct_selected"),
         "Distinct observed storms behind large tokens", "a", "Storms")
    bars(axes[1], lambda m: large(m).get("n_eff_selected"),
         "Effective number of storms", "b", r"$N_{\mathrm{eff}}$")
    bars(axes[2], lambda m: (None if large(m).get("self_match_frac") is None
                             else 100 * large(m)["self_match_frac"]),
         "Large tokens reusing their own source", "c", "%")
    # centroid spread in km: cells are not square on a lat-lon grid
    import ensemble_eval as E
    from rainforge_core.generation import grid_cell_km
    ckm = {r: grid_cell_km(E._load_obs(PR.project_dir(r))) for r in regions}

    def spread_km(m, r):
        c = large(m).get("centroid_sd_cells")
        return None if not c else float(np.hypot(c["y"] * ckm[r][0], c["x"] * ckm[r][1]))

    for j, mode in enumerate(modes):
        axes[3].bar(x + (j - 1) * w, [spread_km(res[r][mode], r) or np.nan for r in regions], w,
                    color=colors[mode])
    axes[3].set_xticks(x); axes[3].set_xticklabels([PR.DISPLAY[r] for r in regions])
    axes[3].set_title(r"$\bf{d}$  Centroid spread of large storms", loc="left")
    axes[3].set_ylabel("km"); axes[3].grid(axis="y", ls=":", alpha=0.4)
    bars(axes[4], lambda m: m["areal_ratio_24h"], "Areal 24-h maximum, synthetic/observed",
         "e", "Ratio")
    axes[4].axhline(1.0, color="k", lw=0.8, ls=":")
    bars(axes[5], lambda m: m["scores"].get("diurnal_occurrence_rmse"), "Diurnal cycle error",
         "f", "RMSE")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("Upper-tail rule and transposition: diversity of the large storms against fidelity",
                 fontsize=10)
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"fig_regions_tail.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[fig] {OUT}/fig_regions_tail.pdf + .png")


def _table(res: dict) -> None:
    print(f"\n{'region':8} {'mode':9} {'large':>6} {'distinct':>8} {'N_eff':>6} {'self%':>6} "
          f"{'moved%':>7} {'med shift':>9} {'areal':>6} " + " ".join(f"{k[:12]:>12}" for k, _ in SCORES))
    for region in PR.REGIONS:
        for mode in MODES:
            m = res[region][mode]
            st = m.get("sources_large") or {}
            sh = (m.get("shift") or {}).get("all") or {}
            print(f"{region:8} {mode:9} {st.get('n_tokens', 0):>6} "
                  f"{st.get('n_distinct_selected', 0):>8} {st.get('n_eff_selected', 0):>6.1f} "
                  f"{100 * st.get('self_match_frac', 0):>6.1f} {100 * sh.get('frac_moved', 0):>7.1f} "
                  f"{(sh.get('shift_cells') or {}).get('median', 0):>9.1f} {m['areal_ratio_24h']:>6.2f} "
                  + " ".join(f"{(m['scores'].get(k) if m['scores'].get(k) is not None else float('nan')):>12.3f}"
                             for k, _ in SCORES))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--members", type=int, default=100)
    ap.add_argument("--year", type=int, default=2020)
    ap.add_argument("--replot", action="store_true")
    ap.add_argument("--serial", action="store_true", help="run the nine jobs one after another")
    ap.add_argument("--tail-flags", default="",
                    help="extra ensemble_eval flags for the tail-rule modes, e.g. "
                         "'--tail-hour-weight 1 --tail-features duration_hours,wet_area_mean,wet_area_max,log_peakedness'")
    ap.add_argument("--regions", default=",".join(PR.REGIONS))
    args = ap.parse_args()
    global TAIL_FLAGS
    TAIL_FLAGS = args.tail_flags.split()
    if not args.replot:
        run_all(args.members, args.year, parallel=not args.serial,
                regions=[r.strip() for r in args.regions.split(",")])
    res = collect(args.members)
    (ROOT / "projects/exp_tail_diversity.json").write_text(json.dumps(res, indent=1, default=float))
    _table(res)
    _figure(res)


if __name__ == "__main__":
    main()
