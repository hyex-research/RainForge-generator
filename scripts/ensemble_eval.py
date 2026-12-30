#!/usr/bin/env python
"""End-to-end **ensemble** evaluation of the RainForge generator.

Why this exists
---------------
Evaluating a stochastic generator on a single synthetic year against a single
(arbitrary) observed year confounds model error with interannual variability.
This script does it properly:

1. (Re)fits the semi-Markov model from the project's typed event catalog using
   the current code (diurnal conditioning + per-type intensity sampling).
2. Generates an **ensemble** of N synthetic realizations (different seeds).
3. Compares them against the **full observed record** (climatology) plus the
   **observed interannual band**, and reports the synthetic **dispersion band**
   and quantitative skill scores (KS / Wasserstein / PBIAS / RMSE).

Usage
-----
    python scripts/ensemble_eval.py \
        --project projects/344a1fc7c635 \
        --members 24 --year 2020 --top-k 5 --out-name ensemble_0001

Outputs ``<project>/evaluation/<out-name>/ensemble_metrics.json`` and prints a
console summary. Pure rainforge_core — no API/server needed.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from rainforge_core.evaluation import compute_ensemble_metrics
from rainforge_core.events import EventExtractionConfig, extract_events
from rainforge_core.generation import (
    AugmentationConfig,  # noqa: E402
    TokenInstantiator, TranspositionConfig, build_climatology_mask_from_events,
    build_climatology_mask_from_record, instantiate_event, postprocess_generated_cube,
    stitch_events, summarize_instantiation,
)
from rainforge_core.models import LEGACY_SEQUENCING, ModelConfig, fit_semi_markov, sample_event_sequence
from rainforge_core.retrieval import (  # noqa: E402
    RetrievalConfig,
    TailConfig,
    build_retrieval_index,
    build_token,
    retrieve_similar_events,
    select_best_match,
)

RETRIEVAL_FEATURES = ["duration_hours", "total_volume", "peak_intensity",
                      "mean_intensity", "wet_area_mean"]


def _load_obs(project: Path) -> xr.DataArray:
    ds = xr.open_dataset(str(project / "normalized" / "normalized.zarr"),
                         engine="zarr", consolidated=False)
    return ds[list(ds.data_vars)[0]]


def _min_dry_hours(project: Path, args) -> float:
    """Shortest dry gap onset alignment may leave: --snap-min-dry, else the
    project's bridging limit (extraction max_gap_hours) + 1."""
    if args.snap_min_dry is not None:
        return float(args.snap_min_dry)
    pj = project / "project.json"
    ex = json.loads(pj.read_text()).get("extraction", {}) if pj.exists() else {}
    return float(ex.get("max_gap_hours", 12)) + 1.0


def _typed_catalog_path(project: Path) -> Path:
    cats = sorted(c for c in (project / "states" / "catalogs").glob("*.parquet")
                  if "backup" not in c.name and "pre_tail" not in c.name)
    if not cats:
        sys.exit(f"No typed catalog under {project/'states'/'catalogs'}")
    return cats[-1]


def load_reference_obs(path: Path, years: str | None = None) -> xr.DataArray:
    """An independent observed record (blocked cross-validation): a raw .nc/.zarr
    cube with dims time/lat/lon, variable 'precipitation', unit mm/h, normalized as
    bootstrap_project does, optionally restricted to the calendar years 'Y1-Y2'."""
    from rainforge_core.io import DimMapping, NormalizeConfig, load_dataset, normalize_dataset
    obs = normalize_dataset(
        load_dataset(str(path), variable="precipitation",
                     dims=DimMapping(time="time", y="lat", x="lon")),
        NormalizeConfig(unit="mm/h"))
    if years:
        y1, y2 = (int(v) for v in years.split("-"))
        obs = obs.sel(time=obs["time"].dt.year.isin(list(range(y1, y2 + 1))))
    return obs.load()


def _find_typed_catalog(project: Path) -> pd.DataFrame:
    return pd.read_parquet(_typed_catalog_path(project))


def _build_event_paths(project: Path) -> dict[int, str]:
    stores = sorted((project / "events" / "stores").glob("*/"))
    if not stores:
        # maybe event_*.zarr directly under stores/
        store_dir = project / "events" / "stores"
    else:
        store_dir = stores[-1]
    paths: dict[int, str] = {}
    for z in sorted(Path(store_dir).glob("event_*.zarr")):
        paths[int(z.stem.split("_")[1])] = str(z)
    if not paths:
        sys.exit(f"No event_*.zarr found under {store_dir}")
    return paths


def _token(row: pd.Series, catalog: pd.DataFrame) -> pd.Series:
    """Build a retrieval token (core ``build_token``: co-sampled features, per-type
    medians for anything missing, plus the tail magnitude and source id)."""
    return build_token(row, catalog, tuple(f for f in RETRIEVAL_FEATURES if f != "duration_hours"))


def _generate_member(model, index, catalog, event_paths, start, end, seed, top_k,
                     extract_cfg=None, strategy="nearest", instantiator=None, records=None,
                     keep=None):
    """Run one full generation realization; return (cube, sim_catalog_df).

    ``instantiator`` (a ``TokenInstantiator``) is the single implementation of
    the micro layer; when None a plain one is built from ``top_k``/``strategy``
    (tail rule and transposition off), which reproduces the original path
    exactly. Per-token instantiation records are appended to ``records`` when
    a list is given. When ``keep`` is a dict it receives the sampled sequence,
    the sampler trace, the instantiation records and the instantiated fields'
    lengths of this member (for ``--save-members``).
    """
    trace = [] if keep is not None else None
    seq = sample_event_sequence(model, start, end, seed=seed, trace=trace)
    if seq.empty:
        return None, None
    if instantiator is None:
        instantiator = TokenInstantiator(catalog, index, event_paths, top_k=top_k,
                                         strategy=strategy)
    inst, infos = [], []
    for _, row in seq.iterrows():
        da, info = instantiator.instantiate(row, seed=seed)
        inst.append(da)
        infos.append(info)
        if records is not None:
            records.append(info)
    if keep is not None:
        keep.update(seq=seq, trace=trace, infos=infos,
                    inst_hours=[int(d.sizes["time"]) for d in inst])
    cube = postprocess_generated_cube(stitch_events(seq, inst, start, end))
    sim_cat = extract_events(cube, config=extract_cfg).to_dataframe()
    return cube, sim_cat


def build_instantiator(catalog, index, event_paths, args, mask_record=None):
    """TokenInstantiator from the CLI flags (tail rule + transposition)."""
    tail_cfg = None
    if args.tail_rule:
        tail_cfg = TailConfig(threshold_quantile=args.tail_q, k=args.tail_k,
                              max_distance=args.tail_max_distance,
                              decluster_hours=args.tail_decluster_hours,
                              hour_weight=args.tail_hour_weight,
                              structural_features=[f.strip() for f in args.tail_features.split(",")],
                              alpha_bounds=(1.0 / args.tail_alpha_max, args.tail_alpha_max),
                              duration_mode=args.tail_duration,
                              max_duration_ratio=(None if args.tail_max_duration_ratio <= 0
                                                  else args.tail_max_duration_ratio),
                              magnitude_weight=args.tail_magnitude_weight,
                              draw=args.tail_draw)
    tcfg = TranspositionConfig(mode=args.transpose, fill=args.shift_fill,
                               placement=args.shift_placement,
                               climatology=args.shift_climatology,
                               multiplier_bound=args.shift_multiplier_bound,
                               min_retained_volume=args.shift_min_retained,
                               radius_mode=args.shift_radius_mode,
                               radius_factor_tail=args.shift_factor_tail,
                               radius_factor_all=args.shift_factor_all,
                               footprint_fraction=args.shift_footprint_fraction,
                               radius_min_km=args.shift_min_km,
                               radius_min_km_all=args.shift_min_km_all,
                               radius_max_km=args.shift_max_km,
                               radius_km_tail=args.shift_km_tail,
                               radius_km_all=args.shift_km_all)
    amode = args.augment if (args.tail_rule or args.augment == "all") else "off"
    acfg = AugmentationConfig(mode=amode, symmetry=args.augment_symmetry, warp=args.augment_warp,
                              warp_scale_cells=args.augment_warp_scale,
                              warp_amplitude_cells=args.augment_warp_amplitude,
                              jacobian_bound=args.augment_jacobian_bound)
    mask = None
    if args.transpose != "off":
        if args.mask_source == "record":
            if mask_record is None:
                raise SystemExit("--transpose needs the project's record for the mask")
            mask = build_climatology_mask_from_record(mask_record, tcfg)
        else:
            from rainforge_core.retrieval import build_tail_pool
            pool = build_tail_pool(catalog, tail_cfg or TailConfig(threshold_quantile=args.tail_q))
            mask = build_climatology_mask_from_events(
                event_paths, pool.members["event_id"].astype(int).tolist(), tcfg)
    return TokenInstantiator(catalog, index, event_paths, top_k=args.top_k,
                             strategy=args.strategy, tail_config=tail_cfg,
                             transposition=tcfg, mask=mask, augmentation=acfg)


def add_instantiation_args(ap) -> None:
    """CLI flags of the tail rule and the transposition, shared by the scripts."""
    g = ap.add_argument_group("upper-tail rule and transposition")
    g.add_argument("--tail-rule", action=argparse.BooleanOptionalAction, default=False,
                   help="instantiate tokens whose peak-24h areal accumulation exceeds the "
                        "POT threshold from a declustered pool of large storms (structural "
                        "similarity, source excluded, Gaussian-weighted pick) instead of the "
                        "nearest analog (default off)")
    g.add_argument("--tail-q", type=float, default=0.95,
                   help="POT threshold quantile of the per-event peak-24h areal accumulation")
    g.add_argument("--tail-k", type=int, default=10, help="tail pool: candidates drawn from")
    g.add_argument("--tail-max-distance", type=float, default=2.0,
                   help="tail pool: maximum structural distance of a candidate")
    g.add_argument("--tail-decluster-hours", type=float, default=None,
                   help="tail pool: dry gap separating independent clusters (default: "
                        "estimated from the exceedances)")
    g.add_argument("--tail-hour-weight", type=float, default=0.0,
                   help="tail pool: weight of the soft onset-hour term (0 = off)")
    g.add_argument("--tail-features", default="duration_hours,wet_area_mean,wet_area_max",
                   help="tail pool: structural features (comma list; 'log_peakedness' = "
                        "log(peak/mean intensity) is a derived shape descriptor)")
    g.add_argument("--tail-alpha-max", type=float, default=2.0,
                   help="tail tokens: coherent factor bounded to [1/max, max]")
    g.add_argument("--tail-duration", choices=["native", "token", "token_daily"], default="native",
                   help="tail analogs: keep the native length with the diurnal phase put on the "
                        "clock (default since v1.0; overrides the token duration), resample hour "
                        "by hour (token), or resample day by day keeping the peak day "
                        "(token_daily, the default before 2026-12-20); token and token_daily are "
                        "kept for sensitivity runs")
    g.add_argument("--tail-max-duration-ratio", type=float, default=2.0,
                   help="tail pool: candidate duration within this factor of the token's "
                        "(<=0 disables the window)")
    g.add_argument("--tail-magnitude-weight", type=float, default=0.5,
                   help="tail pool: weight of a soft log-magnitude term (0 = magnitude is a "
                        "membership criterion only)")
    g.add_argument("--tail-draw", choices=["cycle", "independent"], default="cycle",
                   help="how the large tokens of one member share the pool: cycle (default: "
                        "least-used first among the token's neighbourhood) or independent draws")
    g.add_argument("--shift-fill", choices=["zero", "reflect", "edge"], default="reflect",
                   help="what fills the strip a shift vacates: dry (zero) or the field "
                        "mirrored across the new edge (reflect)")
    g.add_argument("--transpose", choices=["off", "tail", "all"], default="off",
                   help="whole-field shift: none, tail tokens only, or every token (default off)")
    g.add_argument("--shift-placement", choices=["uniform", "kernel"], default="uniform",
                   help="draw the shift uniformly among the admissible ones (default) or with a "
                        "zero-centred Gaussian kernel of width R/2 (needs a radius)")
    g.add_argument("--shift-climatology", choices=["multiplier", "tolerance", "off"],
                   default="multiplier",
                   help="climatology C(y,x): multiply the shifted field by C(dest)/C(origin) "
                        "(default), reject shifts whose anchor changes ln C by more than "
                        "ln(1.3) (the earlier hard constraint), or ignore it")
    g.add_argument("--shift-multiplier-bound", type=float, default=None,
                   help="clip the climatology multiplier C(dest)/C(source) to [1/b, b] (default: unbounded)")
    g.add_argument("--shift-min-retained", type=float, default=0.85,
                   help="a shift must keep at least this fraction of the storm's accumulation "
                        "inside the domain (at most 1 - this is filled)")
    g.add_argument("--shift-radius-mode", choices=["domain", "footprint", "fixed"], default="domain",
                   help="candidate shifts: the whole domain (default, no radius), within a radius "
                        "scaled with the storm's half-maximum footprint, or within a fixed radius")
    g.add_argument("--shift-factor-tail", type=float, default=0.5,
                   help="footprint mode: radius of a tail token = factor x footprint radius")
    g.add_argument("--shift-factor-all", type=float, default=0.2,
                   help="footprint mode: radius of an ordinary token (--transpose all)")
    g.add_argument("--shift-footprint-fraction", type=float, default=0.5,
                   help="footprint = cells with accumulation >= this fraction of the maximum")
    g.add_argument("--shift-min-km", type=float, default=20.0, help="footprint mode: tail lower bound (km)")
    g.add_argument("--shift-min-km-all", type=float, default=20.0, help="footprint mode: ordinary lower bound (km)")
    g.add_argument("--shift-max-km", type=float, default=100.0, help="footprint mode: upper bound (km)")
    g.add_argument("--shift-km-tail", type=float, default=50.0, help="fixed mode: tail radius (km)")
    g.add_argument("--shift-km-all", type=float, default=20.0, help="fixed mode: ordinary radius (km)")
    g.add_argument("--augment", choices=["off", "tail", "all"], default="tail",
                   help="geometric variants of the retrieved field (admissible grid symmetry + "
                        "smooth deformation): none, tail tokens only (default; needs --tail-rule, "
                        "otherwise off), or every token")
    g.add_argument("--augment-symmetry", choices=["auto", "cover", "off", "all"], default="auto",
                   help="auto: a symmetry proposed uniformly and accepted with the ratio of the "
                        "pool's direction and orientation density after to before it (default); "
                        "cover: admissible when any pool storm covers the transformed values "
                        "(earlier rule); off: identity only; all: every grid symmetry")
    g.add_argument("--augment-warp", choices=["uniform", "max", "fixed", "off"], default="uniform",
                   help="smooth random deformation at the pool's core scale: amplitude uniform "
                        "between 0 and the largest the Jacobian bound admits (default), always "
                        "the largest, a fixed rms amplitude, or none")
    g.add_argument("--augment-warp-scale", type=float, default=None,
                   help="deformation scale in cells (default: pool median half-maximum footprint radius)")
    g.add_argument("--augment-warp-amplitude", type=float, default=None,
                   help="fixed mode: deformation rms amplitude in cells")
    g.add_argument("--augment-jacobian-bound", type=float, default=2.0,
                   help="local area may change by at most this factor under the deformation")
    g.add_argument("--mask-source", choices=["record", "tail_events"], default="record",
                   help="climatology C(y,x) for the shift constraint: the record's per-cell "
                        "mean rate (default) or the mean footprint of the tail storms")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--project", required=True, type=Path)
    ap.add_argument("--members", type=int, default=24, help="ensemble size (>=24 recommended)")
    ap.add_argument("--year", type=int, default=2020, help="synthetic year to generate")
    ap.add_argument("--top-k", type=int, default=15,
                    help="retrieval candidate pool (>=10 recommended for diverse strategies; "
                         "nearest ignores it)")
    ap.add_argument("--strategy", default="nearest",
                    choices=["nearest", "weighted_random", "diverse", "diverse_durmatch"],
                    help="analog selection: 'nearest' = default, highest fidelity (verbatim "
                         "reuse; the sequence is still novel — timing is decoupled from the "
                         "record, see diag_calendar.py); 'diverse_durmatch' = optional, adds "
                         "within-event novelty at a small fidelity cost")
    ap.add_argument("--condition-on", choices=["none", "season", "month"], default="month",
                    help="seasonal conditioning of the semi-Markov model "
                         "(default: month, as in every manuscript run). 'none' = stationary "
                         "across the year.")
    ap.add_argument("--couple", action=argparse.BooleanOptionalAction, default=True,
                    help="couple (start_hour,duration,intensity) per event by joint "
                         "resampling (sharpens diurnal cycle; default on)")
    ap.add_argument("--snap", action=argparse.BooleanOptionalAction, default=True,
                    help="diurnal onset-snapping (nudge event start to preferred "
                         "hour; default on). Snapping can only push onsets later "
                         "(ordering bound), inflating gaps -> a dry bias; use "
                         "--no-snap to trade some diurnal sharpness for less dry bias.")
    ap.add_argument("--daily-regime", action="store_true",
                    help="enable the daily active/quiescent regime (multi-day "
                         "clustering / persistence)")
    ap.add_argument("--regime", action="store_true",
                    help="[deprecated] event-level 2-state regime (wrong timescale)")
    ap.add_argument("--out-name", default="ensemble_0001")
    ap.add_argument("--out-dir", type=Path, default=None,
                    help="write the outputs here instead of <project>/evaluation/<out-name>")
    ap.add_argument("--scores", choices=["full", "core"], default="full",
                    help='"full" (default): every diagnostic. "core": skip the spatial-structure '
                         'and continuity diagnostics (power spectrum, variogram, wet-patch size, '
                         'decorrelation length, centroid displacement, temporal increment); all '
                         'other metrics are computed by the same code and equal a "full" run')
    ap.add_argument("--skip-metrics", action="store_true",
                    help="development runs: generate (and with --save-members keep) the "
                         "members, write the provenance, skip the ensemble metrics")
    ap.add_argument("--save-members", action="store_true",
                    help="also keep per-member data under <out>/members/: tokens with the "
                         "sampler trace and instantiation record, re-extracted events, hourly "
                         "wet-cell counts and domain means, per-member statistics")
    g = ap.add_argument_group("sequencing options (defaults = RainForge v1.0, run R3 of the "
                              "v5 revision; --legacy-sequencing restores v5)")
    g.add_argument("--legacy-sequencing", action="store_true",
                   help="v5 sequencing (ModelConfig LEGACY_SEQUENCING); overrides the six "
                        "options below. Reproduces the v5 runs bit for bit.")
    g.add_argument("--gap-convention", choices=["legacy", "dry_hours"], default="dry_hours",
                   help="fitted gap: 'dry_hours' (v1.0) or v5 'legacy' (dry hours + 1)")
    g.add_argument("--gap-month", choices=["legacy", "first_dry_hour"], default="first_dry_hour",
                   help="period keying the gap distribution in fit and sampling")
    g.add_argument("--transition-pairs", choices=["legacy_filtered", "adjacent"],
                   default="adjacent", help="pairs counted by the transition matrices")
    g.add_argument("--transition-month", choices=["origin", "destination"], default="destination",
                   help="period of an adjacent pair: origin or destination start month")
    g.add_argument("--empty-row", choices=["uniform", "month_marginal"], default="month_marginal",
                   help="transition row without pairs: uniform or the period's type frequency")
    g.add_argument("--sequence-order", choices=["legacy", "destination"], default="destination",
                   help="draw the type after the gap, at the tentative onset (v1.0), or before it (v5)")
    g.add_argument("--type-sampling", choices=["markov", "month_marginal"], default="markov",
                   help="next type from the transition row or from the period's frequency")
    g.add_argument("--snap-rule", choices=["nearest", "min_dry", "redraw"], default="nearest",
                   help="onset alignment: nearest target hour (v5), X1b minimum dry gap, "
                        "or X1c gap redraw within the attribute month")
    g.add_argument("--snap-min-dry", type=float, default=None,
                   help="shortest dry gap alignment may leave (default: the project's "
                        "extraction max_gap_hours + 1)")
    g.add_argument("--snap-redraw-max", type=int, default=10, help="X1c: maximum gap redraws (K)")
    g.add_argument("--timing", choices=["align", "phase"], default="align",
                   help="onset placement: align to the attribute row's hour (v5) or R7 phase "
                        "timing (gap conditioned on the end hour, row chosen near the onset hour)")
    g.add_argument("--phase-windows", default="0,1,2,3,4,6",
                   help="R7: circular hour windows tried in turn (comma-separated)")
    g.add_argument("--phase-min-pool", type=int, default=10,
                   help="R7: smallest pool a window level must hold to be used")
    ap.add_argument("--no-figures", action="store_true",
                    help="write report.md but skip matplotlib figures")
    # Blocked cross-validation: evaluate against an INDEPENDENT observed record
    # instead of the project's own (training) record.
    ap.add_argument("--obs", type=Path, default=None,
                    help="raw .nc/.zarr record to evaluate against (default: the "
                         "project's own normalized record). Dims time/lat/lon, "
                         "variable 'precipitation', unit mm/h, as bootstrap_project.")
    ap.add_argument("--obs-years", default=None, metavar="Y1-Y2",
                    help="restrict --obs to these calendar years (the held-out block)")
    ap.add_argument("--max-fit-gap", type=float, default=None,
                    help="drop fitted dry gaps longer than this (hours); needed when "
                         "the training record has a hole (see ModelConfig)")
    add_instantiation_args(ap)
    args = ap.parse_args()
    if args.legacy_sequencing:
        for k, v in LEGACY_SEQUENCING.items():
            setattr(args, k, v)

    project = args.project.resolve()
    if args.obs is not None:
        obs = load_reference_obs(args.obs, args.obs_years)
        print(f"[obs] independent reference {args.obs.name} years={args.obs_years}")
    else:
        obs = _load_obs(project)
    catalog = _find_typed_catalog(project)
    event_paths = _build_event_paths(project)
    print(f"[obs] {obs.sizes['time']} hrs  {str(obs['time'].values[0])[:10]}..{str(obs['time'].values[-1])[:10]}")
    print(f"[catalog] {len(catalog)} events, {catalog['event_type'].nunique()} types")
    print(f"[store] {len(event_paths)} event slices")

    # ── Fit model (diurnal + intensity + seasonal conditioning) ──────────
    cond = None if args.condition_on == "none" else args.condition_on
    cfg = ModelConfig(condition_on=cond, regime_switching=args.regime,
                      daily_regime=args.daily_regime, couple_event_attrs=args.couple,
                      condition_start_hour=args.snap, max_fit_gap_hours=args.max_fit_gap,
                      gap_convention=args.gap_convention, gap_month=args.gap_month,
                      transition_pairs=args.transition_pairs,
                      transition_month=args.transition_month, empty_row=args.empty_row,
                      sequence_order=args.sequence_order, type_sampling=args.type_sampling,
                      snap_rule=args.snap_rule, snap_min_dry_hours=_min_dry_hours(project, args),
                      snap_redraw_max=args.snap_redraw_max, timing=args.timing,
                      phase_windows_h=tuple(int(v) for v in args.phase_windows.split(",")),
                      phase_min_pool=args.phase_min_pool)
    model = fit_semi_markov(catalog, cfg)
    diurnal = bool(model.start_hour_distributions) and cfg.condition_start_hour
    reg = (f"on (P(stay)={np.diag(model.regime_transition).round(2).tolist()})"
           if model.regime_initial.size else "off")
    print(f"[model] {model.n_states} states | diurnal={diurnal} | "
          f"couple={bool(model.event_attr_samples)} | "
          f"daily_regime={bool(model.wet_run_distributions)} | "
          f"condition_on={cfg.condition_on} "
          f"(periods={sorted(model.initial_probs_by_period)}) | regime={reg}")

    index = build_retrieval_index(catalog, RetrievalConfig(features=RETRIEVAL_FEATURES))
    print(f"[retrieval] strategy={args.strategy} top_k={args.top_k}")
    mask_record = _load_obs(project) if args.transpose != "off" else None
    instantiator = build_instantiator(catalog, index, event_paths, args, mask_record)
    isum = instantiator.summary()
    if isum["tail_rule"]:
        tr = isum["tail_rule"]
        print(f"[tail] u={tr['threshold']:.2f} mm (q={tr['threshold_quantile']}), "
              f"{tr['n_exceedances']} exceedances -> {tr['pool_size']} declustered "
              f"(run {tr['decluster_hours']:.0f} h, theta={tr['extremal_index']}), "
              f"k={tr['k']} dmax={tr['max_distance']}")
    if args.transpose != "off":
        print(f"[transpose] mode={args.transpose} radius={args.shift_radius_mode} "
              f"(tail factor {args.shift_factor_tail}, bounds {args.shift_min_km}-{args.shift_max_km} km; "
              f"fixed {args.shift_km_tail} km), mask={isum['transposition']['mask']}")

    start = f"{args.year}-01-01"
    end = f"{args.year}-12-31T23:00"

    # Extract sim events with the SAME parameters the project was built with, so
    # event-level metrics compare like-for-like against the observed catalog.
    extract_cfg = None
    pj = project / "project.json"
    if pj.exists():
        ex = json.loads(pj.read_text()).get("extraction", {})
        if ex:
            extract_cfg = EventExtractionConfig(
                threshold=ex.get("threshold", 0.1),
                wet_fraction_threshold=ex.get("wet_fraction_threshold", 0.0),
                min_duration_hours=ex.get("min_duration_hours", 1),
                max_gap_hours=ex.get("max_gap_hours", 2),
                min_total_volume=ex.get("min_total_volume", 0.0))
            print(f"[extract] sim events use max_gap={extract_cfg.max_gap_hours}h "
                  f"wet_fraction={extract_cfg.wet_fraction_threshold} (matches project)")

    # With an independent reference, the event-level comparison must also be
    # against events of THAT record, extracted exactly as the training events were.
    obs_catalog = catalog
    if args.obs is not None:
        obs_catalog = extract_events(obs, config=extract_cfg).to_dataframe()
        print(f"[obs] {len(obs_catalog)} events re-extracted from the independent record")

    # ── Generate ensemble ────────────────────────────────────────────────
    sims, sim_cats = [], []
    records: list[dict] = []
    members_kept: list[dict] = []
    t0 = time.time()
    phi = float(extract_cfg.wet_fraction_threshold) if extract_cfg is not None else 0.0
    for m in range(args.members):
        keep = {} if args.save_members else None
        cube, sim_cat = _generate_member(
            model, index, catalog, event_paths, start, end, seed=m, top_k=args.top_k,
            extract_cfg=extract_cfg, strategy=args.strategy, instantiator=instantiator,
            records=records, keep=keep)
        if cube is None:
            print(f"  member {m}: empty sequence, skipped")
            continue
        sims.append(cube)
        sim_cats.append(sim_cat)
        if keep is not None:
            members_kept.append(_member_store(m, keep, cube, sim_cat, start, tau=0.1, phi=phi))
        print(f"  member {m:>2}/{args.members}: {len(sim_cat)} events  "
              f"({time.time()-t0:.0f}s elapsed)", flush=True)

    if not sims:
        sys.exit("No ensemble members generated.")

    # Per-member data and provenance are written before the (slow) ensemble
    # metrics, so they survive an interrupted evaluation.
    out_dir = args.out_dir.resolve() if args.out_dir is not None else project / "evaluation" / args.out_name
    out_dir.mkdir(parents=True, exist_ok=True)
    if members_kept:
        _write_members(out_dir / "members", members_kept)
        print(f"[saved] per-member data in {out_dir / 'members'}", flush=True)
    if args.skip_metrics:
        prov = _provenance(project, args, t0, model)
        (out_dir / "run_provenance.json").write_text(json.dumps(prov, indent=2) + "\n")
        (out_dir / "generation_only.json").write_text(json.dumps({
            "generation": {"members": int(len(sims)), "year": args.year, "seeds": "member m uses seed m"},
            "model_config": dict(vars(cfg)), "provenance": prov,
            "instantiator": isum}, indent=2, default=str) + "\n")
        print(f"[saved] generation only (--skip-metrics) in {out_dir}")
        return

    # ── Ensemble evaluation ──────────────────────────────────────────────
    print("[eval] computing ensemble metrics vs full-record climatology ...", flush=True)
    report = compute_ensemble_metrics(
        obs, sims, threshold=0.1,
        obs_catalog=obs_catalog, sim_catalogs=sim_cats,
        spatial=(args.scores == "full"),
    )
    if args.scores != "full":
        report["scores_scope"] = "core: no spatial-structure or continuity diagnostics"
    if args.obs is not None:
        report["independent_reference"] = {
            "obs": str(args.obs), "obs_years": args.obs_years,
            "n_obs_hours": int(obs.sizes["time"]), "n_obs_events": int(len(obs_catalog)),
            "max_fit_gap_hours": args.max_fit_gap,
        }

    # How the retrieved fields were used: transform statistics, source diversity
    # (distinct and effective number of observed storms behind the tail tokens),
    # self-match rate and shift statistics. Reported with every run.
    if instantiator.pool is not None:
        large_u = float(instantiator.pool.threshold)
    elif "peak24_areal" in catalog.columns:
        large_u = float(np.nanquantile(catalog["peak24_areal"].to_numpy(float), args.tail_q))
    else:
        large_u = None
    report["instantiation"] = summarize_instantiation(records, large_threshold=large_u)
    report["instantiator"] = isum
    report["generation"] = {"members": int(len(sims)), "year": args.year,
                            "seeds": "member m uses seed m"}

    report["model_config"] = dict(vars(cfg))
    report["provenance"] = _provenance(project, args, t0, model)
    (out_dir / "run_provenance.json").write_text(json.dumps(report["provenance"], indent=2) + "\n")
    out_path = out_dir / "ensemble_metrics.json"
    out_path.write_text(json.dumps(report, indent=2, default=str) + "\n")
    print(f"[saved] {out_path}")

    # Human-readable report (Markdown + figures)
    import ensemble_report
    written = ensemble_report.write_report(report, out_dir, figures=not args.no_figures)
    print(f"[report] {written['markdown']}")
    if written["figures"]:
        print(f"[report] {len(written['figures'])} figures in {out_dir / 'figures'}")

    _print_summary(report)


# ── Provenance and per-member data (added in the v5 revision) ──────────────

def _sha256(path: Path, chunk: int = 1 << 20) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def _tree_fingerprint(root: Path) -> dict:
    """Cheap fingerprint of a directory tree (zarr stores): file count, total
    size and the SHA-256 of the sorted (relative path, size) list."""
    import hashlib
    root = Path(root)
    files = sorted(p for p in root.rglob("*") if p.is_file())
    h = hashlib.sha256()
    total = 0
    for p in files:
        sz = p.stat().st_size
        total += sz
        h.update(f"{p.relative_to(root)}\t{sz}\n".encode())
    return {"path": str(root), "n_files": len(files), "bytes": total,
            "listing_sha256": h.hexdigest()}


def _git_state(root: Path) -> dict:
    """Commit, whether the tree is dirty, a hash of the tracked changes and the
    hashes of untracked code files, so a run can be tied to the exact code."""
    import hashlib
    import subprocess

    def run(*cmd):
        return subprocess.run(["git", *cmd], cwd=root, capture_output=True, text=True).stdout
    status = run("status", "--porcelain=v1").splitlines()
    code_dirs = ("packages/", "scripts/")
    untracked = {}
    for line in status:
        rel = line[3:]
        if line.startswith("??") and rel.startswith(code_dirs):
            p = root / rel
            for f in ([p] if p.is_file() else sorted(p.rglob("*.py"))):
                untracked[str(f.relative_to(root))] = _sha256(f)
    return {"commit": run("rev-parse", "HEAD").strip(),
            "dirty": bool(status),
            "n_changed_paths": len(status),
            "changed_code_paths": sorted(l[3:] for l in status if l[3:].startswith(code_dirs)),
            "tracked_diff_sha256": hashlib.sha256(run("diff", "HEAD").encode()).hexdigest(),
            "untracked_code_sha256": untracked}


def _provenance(project: Path, args, t0: float, model) -> dict:
    """Everything needed to tie a run to its code, inputs and settings."""
    import datetime as _dt
    import platform
    import scipy
    root = Path(__file__).resolve().parents[1]
    cat = _typed_catalog_path(project)
    stores = sorted((project / "events" / "stores").glob("*/"))
    inputs = {"typed_catalog": {"path": str(cat), "sha256": _sha256(cat)},
              "event_store": _tree_fingerprint(stores[-1] if stores else project / "events" / "stores")}
    pj = project / "project.json"
    if pj.exists():
        inputs["project_json"] = {"path": str(pj), "sha256": _sha256(pj)}
    if args.obs is not None:
        inputs["obs"] = {"path": str(args.obs), "sha256": _sha256(args.obs), "years": args.obs_years}
    else:
        inputs["obs"] = _tree_fingerprint(project / "normalized" / "normalized.zarr")
    return {
        "command": [sys.executable] + sys.argv,
        "cwd": str(Path.cwd()),
        "finished_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "runtime_s": round(time.time() - t0, 1),
        "git": _git_state(root),
        "environment": {"python": platform.python_version(), "platform": platform.platform(),
                        "numpy": np.__version__, "pandas": pd.__version__,
                        "xarray": xr.__version__, "scipy": scipy.__version__},
        "inputs": inputs,
        "arguments": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "seeds": "member m uses seed m",
        "model_states": list(model.states),
    }


def _member_store(m: int, keep: dict, cube, sim_cat, start: str, tau: float, phi: float) -> dict:
    """Per-member tokens (sequence + sampler trace + instantiation record + what
    was written), events, hourly series and statistics, as in the audit replays."""
    from rainforge_core.evaluation.fields import duration_maxima
    from rainforge_core.evaluation.helpers import monthly_mean, wet_fraction
    from rainforge_core.evaluation.scores import _diurnal_occurrence
    vals = cube.values
    n_wet = (vals > tau).sum(axis=(1, 2)).astype(np.int16)
    dm = vals.astype(np.float64).mean(axis=(1, 2))
    n_cells = vals.shape[1] * vals.shape[2]
    T = vals.shape[0]
    tok = keep["seq"].copy().reset_index(drop=True)
    tok.insert(0, "member", m)
    tr = pd.DataFrame(keep["trace"]).drop(columns=["event_id"]).add_prefix("trace_")
    tok = pd.concat([tok, tr.reset_index(drop=True)], axis=1)
    scalar = (int, float, bool, str, np.integer, np.floating, np.bool_, type(None))
    recs = keep["infos"]
    for k in [k for k in dict.fromkeys(k for r in recs for k in r)
              if k not in ("token_index", "seed") and all(isinstance(r.get(k), scalar) for r in recs)]:
        tok["inst_" + k] = [r.get(k) for r in recs]
    tok["inst_hours"] = keep["inst_hours"]
    s_idx = ((tok["start_time"].values.astype("datetime64[ns]") - np.datetime64(start, "ns"))
             / np.timedelta64(1, "h")).astype(int)
    written, above, wetc, depth = [], [], [], []
    for s0, d in zip(s_idx, tok["inst_hours"]):
        a, b = max(s0, 0), min(s0 + d, T)
        written.append(max(b - a, 0))
        above.append(int((n_wet[a:b] / n_cells > phi).sum()))
        wetc.append(int(n_wet[a:b].sum()))
        depth.append(float(dm[a:b].sum()))
    tok["start_idx"] = s_idx
    tok["hours_written"] = written
    tok["hours_above_phi"] = above
    tok["wet_cell_hours"] = wetc
    tok["areal_depth_mm"] = depth
    ev = sim_cat.copy()
    ev.insert(0, "member", m)
    from rainforge_core.evaluation import annual_maxima
    am = annual_maxima(cube, IDF_DURATIONS, areal=False)
    stats = {"wet_fraction": wet_fraction(cube, tau),
             "monthly_climatology": monthly_mean(cube)["values"],
             "diurnal_occurrence": _diurnal_occurrence(cube, tau),
             "duration_maxima": duration_maxima(cube)["max"],
             "n_events": int(len(sim_cat)), "n_tokens": int(len(tok))}
    return {"member": m, "tokens": tok, "events": ev, "n_wet": n_wet, "dm": dm, "stats": stats,
            "annual_max": {dd: np.asarray(am[dd], dtype=np.float32) for dd in IDF_DURATIONS},
            "dry_spell_hist": cell_dry_spell_hist(vals > tau)}


IDF_DURATIONS = (1, 3, 6, 12, 24, 48)


def cell_dry_spell_hist(wet: np.ndarray) -> np.ndarray:
    """Histogram of per-cell dry-spell lengths (hours with R <= tau) of one record
    (time, y, x); spells cut by the start or end of the record are included.
    Entry L counts the dry spells of length L, pooled over cells."""
    T = wet.shape[0]
    w = wet.reshape(T, -1)
    counts = np.zeros(T + 1, dtype=np.int64)
    for c in range(w.shape[1]):
        dry = np.concatenate(([0], (~w[:, c]).astype(np.int8), [0]))
        edges = np.flatnonzero(np.diff(dry))
        if edges.size:
            np.add.at(counts, edges[1::2] - edges[0::2], 1)
    return counts


def _write_members(out: Path, kept: list[dict]) -> None:
    out.mkdir(parents=True, exist_ok=True)
    tok = pd.concat([k["tokens"] for k in kept], ignore_index=True)
    for c in tok.columns:          # object columns mixing None/bool/str -> str for parquet
        if tok[c].dtype == object and not tok[c].map(lambda v: isinstance(v, str) or v is None).all():
            tok[c] = tok[c].map(lambda v: None if v is None else str(v))
    tok.to_parquet(out / "tokens.parquet")
    pd.concat([k["events"] for k in kept], ignore_index=True).to_parquet(out / "events.parquet")
    np.savez_compressed(out / "hourly.npz", members=np.array([k["member"] for k in kept]),
                        n_wet=np.stack([k["n_wet"] for k in kept]),
                        dm=np.stack([k["dm"] for k in kept]))
    np.savez_compressed(out / "annual_maxima.npz", members=np.array([k["member"] for k in kept]),
                        **{f"sim_{d}": np.stack([k["annual_max"][d] for k in kept]) for d in IDF_DURATIONS})
    T = max(len(k["dry_spell_hist"]) for k in kept)
    np.savez_compressed(out / "cell_dry_spells.npz", members=np.array([k["member"] for k in kept]),
                        hist=np.stack([np.pad(k["dry_spell_hist"], (0, T - len(k["dry_spell_hist"])))
                                       for k in kept]))
    (out / "member_stats.json").write_text(
        json.dumps({str(k["member"]): k["stats"] for k in kept}, default=float) + "\n")


def _fmt_band(b: dict) -> str:
    if not b or b.get("mean") is None:
        return "n/a"
    return f"{b['mean']:.4g} [{b['lo']:.4g}, {b['hi']:.4g}]"


def _print_summary(report: dict) -> None:
    d = report["distribution"]
    print("\n" + "=" * 64)
    print(f"ENSEMBLE SUMMARY  (n_members={report['n_members']}, "
          f"band={report['band_percentiles']} pct)")
    print("=" * 64)

    wf = d["wet_fraction"]
    print(f"\nWet fraction")
    print(f"  obs (full record) : {wf['obs']:.4f}")
    print(f"  obs interannual   : {_fmt_band(wf['obs_year_band'])}")
    print(f"  sim ensemble      : {_fmt_band(wf['sim_band'])}")
    inside = (wf['sim_band']['lo'] is not None
              and wf['sim_band']['lo'] <= wf['obs'] <= wf['sim_band']['hi'])
    print(f"  -> obs within sim band? {inside}")

    ec = report.get("event", {}).get("event_count")
    if ec:
        print(f"\nEvent count (per year)")
        print(f"  obs per-year : {_fmt_band(ec['obs_per_year_band'])} "
              f"(total {ec['obs_total']} over {ec['obs_n_years']} yr)")
        print(f"  sim per-year : {_fmt_band(ec['sim_band'])}")

    dl = report.get("spatial", {}).get("decorrelation_length_km")
    if dl:
        print(f"\nSpatial decorrelation length (km)")
        print(f"  obs : {dl['obs']}   sim : {_fmt_band(dl['sim_band'])}")

    ext = report.get("extremes", {})
    if ext.get("intensity_quantiles"):
        iq = ext["intensity_quantiles"]
        print(f"\nIntensity quantiles {iq['quantiles']}")
        print(f"  obs : {iq['obs']}")
        sb = iq["sim_band"]
        print(f"  sim mean : {sb['mean']}")
    if ext.get("duration_maxima"):
        dmx = ext["duration_maxima"]
        print(f"\nDuration-maxima (D-hour accum) durations={dmx['durations']}")
        print(f"  obs : {dmx['obs']}")
        print(f"  sim mean : {dmx['sim_band']['mean']}")

    print(f"\nSkill scores (ensemble mean [band])")
    for k, v in report["scores"].items():
        print(f"  {k:<28} {_fmt_band(v)}")
    print("\nDone. Inspect ensemble_metrics.json for full bands/curves.")


if __name__ == "__main__":
    main()
