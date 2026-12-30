"""EVT body-tail extension for areal extremes (v3: adopted projects, template pool, transposition).

The areal (domain-mean) annual maximum is reproduced by the generator within the
observed record, but a single realization (analog retrieval + bounded rescaling)
cannot exceed it. To supply design areal extremes beyond the record we separate
the two contributions:

  1. MAGNITUDE comes from a peaks-over-threshold (POT) generalized-Pareto fit to
     the OBSERVED per-event peak-24h areal accumulation (``rainforge_core.evaluation.pot``).
     The analytic areal return level extrapolates to any period:
     RL(T) = u + GPD.ppf(1 - 1/(lambda_yr * T)).

  2. The SPATIAL FIELD comes from the generator's upper-tail machinery: a set of
     templates is drawn from the declustered tail pool (events whose peak-24h
     areal accumulation exceeds the same threshold u, one per cluster), each is
     shifted under the climatological constraint (stochastic transposition) and
     coherently rescaled so that its peak-24h areal accumulation equals RL(T).
     Earlier versions always used the single largest observed storm; the set now
     reports how many distinct observed storms it draws on.

Data source: the ADOPTED project of each region (scripts/paper_regions.py), the
same libraries as every other number in the paper. The script refuses anything
else.

Outputs:
    projects/exp_areal_evt.json                                  all regions (fig_areal_evt.py reads it)
    projects/<adopted>/designstorm/areal_evt_templates_<T>yr.npz 24-h depth maps of the templates

Run:
    python scripts/exp_areal_evt.py                 # all regions
    python scripts/exp_areal_evt.py --region saudi
    python scripts/exp_areal_evt.py --transpose off # templates without the shift
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import gumbel_r

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import ensemble_eval as ee  # noqa: E402
import paper_regions as PR  # noqa: E402
from rainforge_core.evaluation import (  # noqa: E402
    bootstrap_ci, fit_pot, per_event_peaks, rl_from_pot, threshold_sweep)
from rainforge_core.events import PEAK_AREAL_COLUMN, has_tail_features, rolling_sum  # noqa: E402
from rainforge_core.generation import (  # noqa: E402
    AugmentationConfig, DesignStormConfig, TranspositionConfig, build_climatology_mask_from_record,
    synthesize_design_storms)
from rainforge_core.retrieval import TailConfig, build_tail_pool  # noqa: E402

D = 24
ALL_REGIONS = list(PR.REGIONS)
RPS = (2, 10, 50, 100, 500, 1000)
DESIGN_T = (100, 1000)
N_BOOT = 600


def run_region(region: str, q: float, n_templates: int, max_scale: float,
               transpose: str, seed: int, fill: str = "reflect", radius: dict | None = None,
               selection: str = "farthest", augmentation: AugmentationConfig | None = None) -> dict:
    project = PR.require_adopted(PR.project_dir(region), region)
    obs = ee._load_obs(project)
    catalog = ee._find_typed_catalog(project)
    event_paths = ee._build_event_paths(project)
    if not has_tail_features(catalog):
        sys.exit(f"{project.name}: catalog lacks {PEAK_AREAL_COLUMN}; run scripts/augment_catalogs.py")

    m = np.nan_to_num(obs.mean(dim=["y", "x"]).values.astype(float), nan=0.0)
    t = pd.to_datetime(obs["time"].values).to_numpy()
    years = pd.to_datetime(obs["time"].values).year.to_numpy()
    n_years = len(np.unique(years))
    obs_max_cell = float(np.nan_to_num(obs.values, nan=0.0).max())   # ever-observed cell intensity

    # ── POT fit on per-event peak-24h areal accumulation ─────────────────
    peaks = per_event_peaks(m, t, catalog, D)
    # Safety net: the catalog magnitude the tail rule uses must be the very
    # quantity the POT is fitted to. Any drift between the two is a bug.
    cat_m = catalog[PEAK_AREAL_COLUMN].to_numpy(dtype=float)
    if not np.allclose(peaks, cat_m, atol=2e-3, rtol=1e-4):
        sys.exit(f"{project.name}: catalog {PEAK_AREAL_COLUMN} differs from the POT peaks "
                 f"(max |diff| = {np.abs(peaks - cat_m).max():.4f}); re-run augment_catalogs.py --force")
    event_years = pd.to_datetime(catalog["start_time"]).dt.year.to_numpy()
    fit = fit_pot(peaks, q, n_years)
    if fit is None:
        sys.exit(f"{project.name}: too few exceedances for a GPD fit at q={q}")
    u, xi, sigma, lam_yr = fit
    excess = peaks[peaks > u] - u
    obs_record = float(peaks.max())

    def rl_pot(T):
        return rl_from_pot(u, xi, sigma, lam_yr, T)

    ci = bootstrap_ci(peaks, event_years, q, RPS, n_boot=N_BOOT)
    sweep = threshold_sweep(peaks, n_years)

    # block-maxima Gumbel on the areal annual maxima (the unstable reference)
    amax = np.array([rolling_sum(m[years == y], D).max() for y in np.unique(years)])
    g_loc, g_scale = gumbel_r.fit(amax)

    def rl_gumbel(T):
        return float(gumbel_r.ppf(1.0 - 1.0 / T, loc=g_loc, scale=g_scale))

    return_levels = {int(T): {"pot": rl_pot(T), "ci90": ci[int(T)], "obs_gumbel": rl_gumbel(T)}
                     for T in RPS}

    # ── field synthesis: templates from the declustered tail pool ────────
    pool = build_tail_pool(catalog, TailConfig(threshold_quantile=q))
    if not np.isclose(pool.threshold, u):
        sys.exit(f"{project.name}: tail-pool threshold {pool.threshold:.4f} != POT u {u:.4f}")
    tcfg = TranspositionConfig(mode=transpose, fill=fill, **(radius or {}))
    mask = build_climatology_mask_from_record(obs, tcfg) if transpose != "off" else None
    out_dir = project / "designstorm"
    out_dir.mkdir(parents=True, exist_ok=True)
    synth = {}
    for T in DESIGN_T:
        target = rl_pot(T)
        recs, maps, summary = synthesize_design_storms(
            pool, event_paths, target, DesignStormConfig(n_templates=n_templates,
                                                         max_scale=max_scale, seed=seed,
                                                         selection=selection),
            transposition=tcfg, mask=mask, obs_max_cell=obs_max_cell, augmentation=augmentation)
        npz = out_dir / f"areal_evt_templates_{T}yr.npz"
        np.savez_compressed(npz, depth=np.stack(maps), y=obs["y"].values, x=obs["x"].values,
                            event_id=np.array([r["event_id"] for r in recs]),
                            scale_factor=np.array([r["scale_factor"] for r in recs]),
                            shift_dy=np.array([r["shift_dy"] for r in recs]),
                            shift_dx=np.array([r["shift_dx"] for r in recs]))
        synth[int(T)] = {"target_areal": float(target), "summary": summary, "templates": recs,
                         "npz": str(npz.relative_to(ROOT))}

    return dict(region=region, project=project.name, q=q, u=u, gpd_xi=float(xi),
                gpd_sigma=float(sigma), lam_per_year=float(lam_yr), n_exceed=int(excess.size),
                n_years=int(n_years), obs_record_areal=obs_record, obs_max_cell=obs_max_cell,
                return_levels=return_levels, threshold_sweep=sweep,
                tail_pool=pool.summary(), transposition={"mode": transpose, "radius": {k: getattr(tcfg, k) for k in (
                    "radius_mode", "radius_factor_tail", "footprint_fraction", "radius_min_km",
                    "radius_max_km", "radius_km_tail")},
                                                        "placement": tcfg.placement,
                                                        "climatology": tcfg.climatology,
                                                        "min_retained_volume": tcfg.min_retained_volume,
                                                        "fill": fill,
                                                        "mask": mask.summary() if mask else None},
                design=dict(n_templates=n_templates, max_scale=max_scale, seed=seed,
                            selection=selection,
                            augmentation=(augmentation.__dict__ if augmentation else {"mode": "off"})),
                field_synthesis=synth)


def report(r):
    print(f"\n=== {r['region']} [{r['project']}]  (u={r['u']:.2f}, GPD xi={r['gpd_xi']:+.3f} "
          f"sigma={r['gpd_sigma']:.2f}, lambda/yr={r['lam_per_year']:.2f}, n_exceed={r['n_exceed']}, "
          f"obs record={r['obs_record_areal']:.1f}) ===")
    print(f"  areal-24h return levels:  {'T':>5} {'POT':>7} {'[5-95% CI]':>18} {'Gumbel(24yr)':>13}")
    for T in RPS:
        rl = r["return_levels"][T]
        lo, hi = rl["ci90"]
        ci = f"[{lo:.0f}, {hi:.0f}]" if np.isfinite(lo) else "[n/a]"
        print(f"  {'':24}{T:>5} {rl['pot']:7.1f} {ci:>18} {rl['obs_gumbel']:13.1f}")
    sw = r["threshold_sweep"]
    print("  threshold stability:  " + " | ".join(
        f"q={s['q']:.3f} xi={s['xi']:+.2f} RL1000={s['rl1000']:.0f}(n={s['n_exceed']})" for s in sw))
    tp = r["tail_pool"]
    print(f"  tail pool: {tp['n_exceedances']} exceedances -> {tp['pool_size']} declustered "
          f"(run {tp['decluster_hours']:.0f} h, theta={tp['extremal_index']})")
    for T in DESIGN_T:
        s = r["field_synthesis"][T]["summary"]
        f = [x["scale_factor"] for x in r["field_synthesis"][T]["templates"]]
        pc = [x["peak_cell_vs_obs"] for x in r["field_synthesis"][T]["templates"]]
        corr = (f", max pattern corr {s['pattern_corr_max']:.2f}" if "pattern_corr_max" in s else "")
        au = s.get("augmentation", {})
        if au.get("mode", "off") != "off":
            corr += f", symmetries {au['symmetry_counts']}, deformation median {au['warp_amplitude_median_cells']:.2f} cells"
        print(f"  design {T}-yr: {s['n_templates']} templates from {s['n_distinct_sources']} distinct "
              f"storms (N_eff {s['n_eff_sources']:.1f}; {s['n_eligible']} eligible, "
              f"{s['n_repeats']} repeats{corr}), "
              f"{s['n_shifted']} shifted, centroid sd ({s['centroid_sd']['y']:.2f}, "
              f"{s['centroid_sd']['x']:.2f}) deg, factor {min(f):.2f}-{max(f):.2f}, "
              f"peak cell {100*min(pc):.0f}-{100*max(pc):.0f}% of obs max")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--region", default=None, choices=ALL_REGIONS)
    ap.add_argument("--threshold-q", type=float, default=0.95)
    ap.add_argument("--n-templates", type=int, default=20)
    ap.add_argument("--max-scale", type=float, default=2.0,
                    help="templates must reach RL(T) with a coherent factor <= this")
    ap.add_argument("--transpose", choices=["off", "tail"], default="tail")
    ap.add_argument("--selection", choices=["farthest", "random"], default="farthest",
                    help="template set: farthest-point order by pattern dissimilarity (default) "
                         "or random without replacement")
    ap.add_argument("--augment", choices=["off", "tail"], default="tail",
                    help="geometric variants of the templates (admissible symmetry + deformation)")
    ap.add_argument("--augment-symmetry", choices=["auto", "cover", "off", "all"], default="auto")
    ap.add_argument("--augment-warp", choices=["uniform", "max", "fixed", "off"], default="uniform")
    ap.add_argument("--shift-placement", choices=["uniform", "kernel"], default="uniform")
    ap.add_argument("--shift-climatology", choices=["multiplier", "tolerance", "off"], default="multiplier")
    ap.add_argument("--shift-min-retained", type=float, default=0.85)
    ap.add_argument("--shift-radius-mode", choices=["domain", "footprint", "fixed"], default="domain")
    ap.add_argument("--shift-factor-tail", type=float, default=0.5)
    ap.add_argument("--shift-footprint-fraction", type=float, default=0.5)
    ap.add_argument("--shift-min-km", type=float, default=20.0)
    ap.add_argument("--shift-max-km", type=float, default=100.0)
    ap.add_argument("--shift-km-tail", type=float, default=50.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--shift-fill", choices=["zero", "reflect", "edge"], default="reflect",
                    help="strip a template shift vacates: dry or the field mirrored across the edge")
    args = ap.parse_args()
    regions = [args.region] if args.region else ALL_REGIONS
    out_path = ROOT / "projects/exp_areal_evt.json"
    out = json.loads(out_path.read_text()) if (out_path.exists() and args.region) else {}
    for region in regions:
        r = run_region(region, args.threshold_q, args.n_templates, args.max_scale,
                       args.transpose, args.seed, fill=args.shift_fill, selection=args.selection,
                       augmentation=AugmentationConfig(mode=args.augment, symmetry=args.augment_symmetry,
                                                       warp=args.augment_warp),
                       radius=dict(radius_mode=args.shift_radius_mode,
                                   placement=args.shift_placement,
                                   climatology=args.shift_climatology,
                                   min_retained_volume=args.shift_min_retained,
                                   radius_factor_tail=args.shift_factor_tail,
                                   footprint_fraction=args.shift_footprint_fraction,
                                   radius_min_km=args.shift_min_km, radius_max_km=args.shift_max_km,
                                   radius_km_tail=args.shift_km_tail))
        out[region] = r
        report(r)
    out_path.write_text(json.dumps(out, indent=1, default=float))
    print(f"\n[saved] {out_path}")


if __name__ == "__main__":
    main()
