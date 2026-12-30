#!/usr/bin/env python
"""End-to-end RainForge pipeline runner driven by a YAML config file.

Usage:
    conda run -n rainforge python scripts/run_pipeline.py --config <config.yaml>
    conda run -n rainforge python scripts/run_pipeline.py -c <config.yaml> -o <output_dir>
    conda run -n rainforge python scripts/run_pipeline.py --verify <provenance.json>

The script reads all user-tunable parameters from a YAML config, then runs
the full pipeline (io -> events -> states -> models -> retrieval ->
generation -> evaluation) on the configured dataset, writes every
intermediate and final artifact under the output directory, and captures
both progress and any errors in pipeline.log.

Every run also writes a complete reproducibility record: ``provenance.json``
(machine-readable) and ``PROVENANCE.md`` (human-readable), covering the
identity and checksum of the input data, the preprocessing applied, the fully
resolved parameter set including defaults, every random seed, the code commit
and library versions, an ordered log of the actions performed with timings, the
measured instantiation transforms, and the checksum of every artifact produced.
``--verify <provenance.json>`` re-checks a recorded run against the current
files, code and environment and reports what has drifted.

Exit codes:
    0 - success
    1 - pipeline ran but failed at some step (see pipeline.log)
    2 - bad invocation (missing/invalid config)

See scripts/pipeline_config.example.yaml for a fully commented template.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import gumbel_r

try:
    import yaml
except ImportError:
    sys.stderr.write(
        "ERROR: PyYAML is required to read the config file.\n"
        "Install with `conda install -n rainforge pyyaml` or `pip install pyyaml`.\n"
    )
    sys.exit(2)

from rainforge_core.events import (
    EventExtractionConfig,
    PEAK_AREAL_COLUMN,
    build_event_store,
    extract_events,
    label_event_series,
    rolling_sum,
)
from rainforge_core.evaluation import (
    bootstrap_ci,
    build_evaluation_report,
    compute_distribution_metrics,
    compute_ensemble_metrics,
    compute_event_metrics,
    compute_spatial_metrics,
    fit_pot,
    per_event_peaks,
    rl_from_pot,
    threshold_sweep,
)
from rainforge_core.generation import (
    AugmentationConfig,
    DesignStormConfig,
    PostprocessConfig,
    TokenInstantiator,
    TranspositionConfig,
    build_climatology_mask_from_events,
    build_climatology_mask_from_record,
    postprocess_generated_cube,
    stitch_events,
    summarize_instantiation,
    synthesize_design_storms,
)
from rainforge_core.provenance import (
    ProvenanceRecorder,
    format_verify_report,
    verify,
)
from rainforge_core.io import (
    DimMapping,
    NormalizeConfig,
    load_dataset,
    normalize_dataset,
    profile_dataset,
    save_profile_json,
    save_project_dataset,
)
from rainforge_core.models import (
    ModelConfig,
    SemiMarkovModel,
    fit_semi_markov,
    sample_event_sequence,
    validate_model,
)
from rainforge_core.retrieval import (
    RetrievalConfig,
    TailConfig,
    build_tail_pool,
    build_retrieval_index,
    retrieve_similar_events,
    select_best_match,
)
from rainforge_core.states import (
    ClusterTypeConfig,
    RuleTypeConfig,
    assign_event_types_cluster,
    assign_event_types_rule_based,
    save_event_type_definition,
)
from rainforge_core.states.models import BinSpec

log = logging.getLogger("rainforge.pipeline")

MONTH_TO_SEASON = {
    12: "DJF", 1: "DJF", 2: "DJF",
    3: "MAM", 4: "MAM", 5: "MAM",
    6: "JJA", 7: "JJA", 8: "JJA",
    9: "SON", 10: "SON", 11: "SON",
}


def setup_logging(out_dir: Path) -> Path:
    log_path = out_dir / "pipeline.log"
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    for h in list(root.handlers):
        root.removeHandler(h)
    fmt = logging.Formatter(
        "%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    fh = logging.FileHandler(log_path, mode="w", encoding="utf-8")
    fh.setFormatter(fmt)
    root.addHandler(sh)
    root.addHandler(fh)
    return log_path


def load_config(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ValueError(
            f"Config file {path} must contain a YAML mapping at the top level."
        )
    return cfg


def require(cfg: dict, dotted: str) -> Any:
    cur = cfg
    for part in dotted.split("."):
        if not isinstance(cur, dict) or part not in cur:
            raise KeyError(f"Missing required config key: {dotted}")
        cur = cur[part]
    return cur


def step_io(cfg: dict, out_dir: Path, prov: ProvenanceRecorder):
    input_path = Path(require(cfg, "input.path")).expanduser()
    variable = require(cfg, "input.variable")
    dims_cfg = cfg["input"].get("dims") or {}
    units = cfg["input"].get("units")
    # Optional free-form dataset identity (product, version, DOI, extent, ...).
    dataset_id = dict(cfg["input"].get("dataset") or {})

    log.info("[1/7] IO: loading %s (variable=%s)", input_path, variable)
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    dim_mapping = DimMapping(
        time=dims_cfg.get("time", "time"),
        y=dims_cfg.get("y", "y"),
        x=dims_cfg.get("x", "x"),
    )
    prov.record_input(input_path, role="input-data", variable=variable,
                      **dataset_id)
    prov.record_resolved("io", {
        "input_path": str(input_path),
        "variable": variable,
        "dims": {"time": dim_mapping.time, "y": dim_mapping.y, "x": dim_mapping.x},
        "units": units,
        "dataset": dataset_id or None,
    })

    da_raw = load_dataset(str(input_path), variable=variable, dims=dim_mapping)
    da = normalize_dataset(da_raw, NormalizeConfig(unit=units))

    profile = profile_dataset(da)
    prov.record_preprocessing(
        "load-and-normalize",
        source_dims={"time": dim_mapping.time, "y": dim_mapping.y, "x": dim_mapping.x},
        renamed_to=["time", "y", "x"], declared_units=units,
        shape=list(da.shape), time_start=profile.time_start,
        time_end=profile.time_end, missing_ratio=profile.missing_ratio,
    )
    save_profile_json(profile, str(out_dir / "profile.json"))
    zarr_path = save_project_dataset(da, str(out_dir / "normalized"))

    log.info(
        "[1/7] IO: shape=%s, %s -> %s, missing=%.4f",
        tuple(da.shape), profile.time_start, profile.time_end, profile.missing_ratio,
    )
    prov.record_output(out_dir / "profile.json", role="data-profile")
    prov.record_output(Path(zarr_path), role="normalized-cube")
    return da, profile, zarr_path


def step_events(cfg: dict, da, out_dir: Path, prov: ProvenanceRecorder):
    ec = cfg.get("events", {}) or {}
    event_cfg = EventExtractionConfig(
        threshold=float(ec.get("threshold", 0.1)),
        wet_fraction_threshold=float(ec.get("wet_fraction_threshold", 0.0)),
        min_duration_hours=int(ec.get("min_duration_hours", 1)),
        max_gap_hours=int(ec.get("max_gap_hours", 2)),
        min_total_volume=float(ec.get("min_total_volume", 0.0)),
    )
    prov.record_resolved("events", event_cfg)
    log.info(
        "[2/7] Events: threshold=%.3f min_duration=%dh max_gap=%dh min_volume=%.2f",
        event_cfg.threshold, event_cfg.min_duration_hours,
        event_cfg.max_gap_hours, event_cfg.min_total_volume,
    )
    catalog = extract_events(da, event_cfg)
    df_cat = catalog.to_dataframe()
    df_cat.to_csv(str(out_dir / "event_catalog.csv"), index=False)
    try:
        df_cat.to_parquet(str(out_dir / "event_catalog.parquet"), index=False)
    except Exception as e:
        log.warning("Parquet save skipped (%s); CSV still available.", e)

    df_labels = label_event_series(da, catalog)
    df_labels.to_csv(str(out_dir / "hourly_labels.csv"), index=False)

    store = build_event_store(da, catalog, str(out_dir / "event_slices"))
    log.info(
        "[2/7] Events: %d events extracted, %d slices saved",
        len(catalog), len(store.event_paths),
    )
    for name, role in [("event_catalog.csv", "event-catalog"),
                       ("hourly_labels.csv", "hourly-event-labels"),
                       ("event_slices", "event-library")]:
        prov.record_output(out_dir / name, role=role)
    return catalog, df_cat, store


def _jsonable_bins(rule_cfg) -> dict:
    """Resolved rule-based typing parameters, flattened for the provenance record."""
    return {
        "intensity_bins": list(rule_cfg.intensity_bins.edges),
        "duration_bins": list(rule_cfg.duration_bins.edges),
        "area_bins": list(rule_cfg.area_bins.edges) if rule_cfg.area_bins else None,
    }


def step_states(cfg: dict, df_cat, out_dir: Path, prov: ProvenanceRecorder):
    sc = cfg.get("states", {}) or {}
    method = sc.get("method", "rule_based")

    if method == "rule_based":
        rb = sc.get("rule_based", {}) or {}
        rule_cfg = RuleTypeConfig(
            intensity_bins=BinSpec(edges=[float(x) for x in rb.get("intensity_bins", [1.0, 5.0])]),
            duration_bins=BinSpec(edges=[float(x) for x in rb.get("duration_bins", [6, 24])]),
            area_bins=(
                BinSpec(edges=[float(x) for x in rb["area_bins"]])
                if rb.get("area_bins") else None
            ),
        )
        log.info(
            "[3/7] States: rule_based intensity=%s duration=%s area=%s",
            rule_cfg.intensity_bins.edges,
            rule_cfg.duration_bins.edges,
            rule_cfg.area_bins.edges if rule_cfg.area_bins else None,
        )
        prov.record_resolved("states", {"method": "rule_based", **_jsonable_bins(rule_cfg)})
        df_typed = assign_event_types_rule_based(df_cat, rule_cfg)
        type_def = {
            "method": "rule_based",
            "intensity_bins": rule_cfg.intensity_bins.edges,
            "duration_bins": rule_cfg.duration_bins.edges,
            "area_bins": rule_cfg.area_bins.edges if rule_cfg.area_bins else None,
        }
    elif method == "kmeans":
        km = sc.get("kmeans", {}) or {}
        cluster_cfg = ClusterTypeConfig(
            n_clusters=int(km.get("n_clusters", 6)),
            features=list(km.get("features", [
                "duration_hours", "mean_intensity", "peak_intensity",
                "total_volume", "wet_area_mean",
            ])),
            random_state=int(km.get("random_state", 42)),
        )
        log.info(
            "[3/7] States: kmeans n_clusters=%d features=%s",
            cluster_cfg.n_clusters, cluster_cfg.features,
        )
        prov.record_resolved("states", {"method": "kmeans", **cluster_cfg.__dict__})
        df_typed, summary = assign_event_types_cluster(df_cat, cluster_cfg)
        type_def = {"method": "kmeans", **summary}
    else:
        raise ValueError(
            f"Unknown states.method: {method!r}. Use 'rule_based' or 'kmeans'."
        )

    df_typed.to_csv(str(out_dir / "event_catalog_typed.csv"), index=False)
    save_event_type_definition(type_def, str(out_dir / "event_type_definition.json"))
    n_types = int(df_typed["event_type"].nunique())
    log.info("[3/7] States: %d distinct event types", n_types)
    prov.record_output(out_dir / "event_catalog_typed.csv", role="typed-event-catalog")
    prov.record_output(out_dir / "event_type_definition.json", role="event-type-definition")
    return df_typed


def step_model(cfg: dict, df_typed, out_dir: Path, prov: ProvenanceRecorder):
    mc = cfg.get("model", {}) or {}
    condition_on = mc.get("condition_on")
    if condition_on not in (None, "month", "season"):
        raise ValueError(
            f"model.condition_on must be null, 'month', or 'season', got {condition_on!r}"
        )
    gap_mode = mc.get("gap_mode", "per_type")
    if gap_mode not in ("per_type", "global"):
        raise ValueError(
            f"model.gap_mode must be 'per_type' or 'global', got {gap_mode!r}"
        )

    model_cfg = ModelConfig(
        condition_on=condition_on,
        gap_mode=gap_mode,
        min_events=int(mc.get("min_events", 3)),
        couple_event_attrs=bool(mc.get("couple_event_attrs", False)),
        condition_start_hour=bool(mc.get("condition_start_hour", True)),
        daily_regime=bool(mc.get("daily_regime", False)),
    )
    prov.record_resolved("model", model_cfg)
    log.info(
        "[4/7] Model: fitting semi-Markov (condition_on=%s, gap_mode=%s, couple=%s, "
        "diurnal=%s, daily_regime=%s)",
        model_cfg.condition_on, model_cfg.gap_mode, model_cfg.couple_event_attrs,
        model_cfg.condition_start_hour, model_cfg.daily_regime,
    )
    model = fit_semi_markov(df_typed, model_cfg)
    model.save_summary(str(out_dir / "model_summary.json"))
    model.save(str(out_dir / "model.json"))

    tm = model.transition_matrices.get("all")
    if tm is not None:
        pd.DataFrame(tm, index=model.states, columns=model.states).to_csv(
            str(out_dir / "transition_matrix.csv")
        )

    # Self-validation as a sanity check
    report = validate_model(model, df_typed)
    rdict = report.to_dict()
    (out_dir / "model_validation.json").write_text(
        json.dumps(rdict, indent=2, default=str) + "\n"
    )
    log.info(
        "[4/7] Model: %d states fitted, transition_rmse=%s",
        model.n_states, rdict.get("transition_rmse"),
    )
    for name, role in [("model.json", "fitted-model"),
                       ("model_summary.json", "model-summary"),
                       ("model_validation.json", "model-self-validation")]:
        prov.record_output(out_dir / name, role=role)
    return model


def _generate_member(model, instantiator, start, end, seed):
    """One realization: sample sequence -> retrieve -> instantiate -> stitch.

    The micro layer is the core ``TokenInstantiator`` (the same object the
    evaluation scripts use): ordinary tokens take their nearest/weighted analog,
    tokens above the POT threshold take a tail analog when the tail rule is on,
    and fields are shifted when transposition is on. Returns
    (cube, synth_sequence, match_df, instantiation_records); cube is None if
    no event could be instantiated.
    """
    synth = sample_event_sequence(model, start_time=start, end_time=end, seed=seed)
    if len(synth) == 0:
        return None, synth, pd.DataFrame(), []

    match_log: list[dict] = []
    inst_events, used_rows, records = [], [], []
    for i, (_, row) in enumerate(synth.iterrows()):
        try:
            ev_da, info = instantiator.instantiate(row, seed=seed)
        except Exception as e:
            log.error("Instantiation failed for token %d (type=%s): %s", i, row["event_type"], e)
            continue
        inst_events.append(ev_da)
        used_rows.append(row)
        records.append({"seed": int(seed), **info})
        match_log.append({
            "synth_idx": i,
            "matched_event_id": int(info["event_id"]),
            "source_event_id": info.get("source_event_id"),
            "tail": bool(info.get("tail", False)),
            "distance": (round(float(info["retrieval_distance"]), 4)
                         if info.get("retrieval_distance") is not None
                         else (round(float(info["tail_distance"]), 4)
                               if info.get("tail_distance") is not None else None)),
            "fallback_level": info.get("retrieval_fallback_level"),
            "shift_dy": int(info.get("shift_dy", 0)), "shift_dx": int(info.get("shift_dx", 0)),
            "alpha": round(float(info["alpha"]), 4),
        })

    match_df = pd.DataFrame(match_log)
    if not inst_events:
        return None, synth, match_df, records
    used_df = pd.DataFrame(used_rows).reset_index(drop=True)
    cube = stitch_events(used_df, inst_events, start, end)
    return cube, synth, match_df, records


def _build_instantiator(gc: dict, df_typed, store, index, retrieval_cfg, da, prov):
    """TokenInstantiator from the generation config (tail rule + transposition)."""
    rc = gc.get("retrieval", {}) or {}
    top_k = int(rc.get("top_k", 5))
    strategy = rc.get("selection_strategy", "weighted_random")
    max_scale = gc.get("max_intensity_scale", 5.0)

    tr = gc.get("tail_rule", {}) or {}
    tail_cfg = None
    if tr.get("enabled", False):
        if PEAK_AREAL_COLUMN not in df_typed.columns:
            raise RuntimeError("tail_rule needs the %s column in the catalog" % PEAK_AREAL_COLUMN)
        tail_cfg = TailConfig(
            threshold_quantile=float(tr.get("threshold_q", 0.95)),
            k=int(tr.get("k", 10)),
            max_distance=float(tr.get("max_distance", 2.0)),
            min_pool=int(tr.get("min_pool", 3)),
            decluster_hours=tr.get("decluster_hours"),
            alpha_bounds=tuple(tr.get("alpha_bounds", [0.5, 2.0])),
            rescale_on=tr.get("rescale_on", "peak24_areal"),
            structural_features=list(tr.get("structural_features",
                                            ["duration_hours", "wet_area_mean", "wet_area_max"])),
            month_weight=float(tr.get("month_weight", 1.0)),
            type_weight=float(tr.get("type_weight", 0.5)),
            hour_weight=float(tr.get("hour_weight", 0.0)),
            duration_mode=tr.get("duration_mode", "native"),
            max_duration_ratio=tr.get("max_duration_ratio", 2.0),
            magnitude_weight=float(tr.get("magnitude_weight", 0.5)),
            draw=tr.get("draw", "cycle"),
        )
    tp = gc.get("transposition", {}) or {}
    tcfg = TranspositionConfig(
        mode=tp.get("mode", "off"),
        placement=tp.get("placement", "uniform"),
        climatology=tp.get("climatology", "multiplier"),
        multiplier_bound=tp.get("multiplier_bound"),
        radius_mode=tp.get("radius_mode", "domain"),
        radius_factor_tail=float(tp.get("radius_factor_tail", 0.5)),
        radius_factor_all=float(tp.get("radius_factor_all", 0.2)),
        footprint_fraction=float(tp.get("footprint_fraction", 0.5)),
        radius_min_km=float(tp.get("radius_min_km", 20.0)),
        radius_min_km_all=float(tp.get("radius_min_km_all", 20.0)),
        radius_max_km=float(tp.get("radius_max_km", 100.0)),
        radius_km_tail=float(tp.get("radius_km_tail", 50.0)),
        radius_km_all=float(tp.get("radius_km_all", 20.0)),
        coords=tp.get("coords", "degrees"),
        min_retained_volume=float(tp.get("min_retained_volume", 0.85)),
        climatology_tolerance=float(np.log(float(tp.get("climatology_tolerance_factor", 1.3)))),
        climatology_smoothing=float(tp.get("climatology_smoothing", 2.0)),
        anchor=tp.get("anchor", "centroid"),
        fill=tp.get("fill", "reflect"),
    )
    if tcfg.mode == "tail" and tail_cfg is None:
        raise RuntimeError("transposition.mode 'tail' needs generation.tail_rule.enabled: true")
    mask = None
    if tcfg.mode != "off":
        src = tp.get("mask_source", "record")
        if src == "record":
            mask = build_climatology_mask_from_record(da, tcfg)
        else:
            pool = build_tail_pool(df_typed, tail_cfg or TailConfig())
            mask = build_climatology_mask_from_events(
                store.event_paths, pool.members["event_id"].astype(int).tolist(), tcfg)
    acfg = _augmentation_config(gc, tail_cfg is not None)
    inst = TokenInstantiator(df_typed, index, store.event_paths, top_k=top_k,
                             strategy=strategy, max_intensity_scale=max_scale,
                             tail_config=tail_cfg, transposition=tcfg, mask=mask,
                             augmentation=acfg)
    prov.record_resolved("tail_rule", (inst.pool.summary() if inst.pool else {"enabled": False}))
    prov.record_resolved("transposition", inst.summary()["transposition"])
    prov.record_resolved("augmentation", inst.summary()["augmentation"])
    return inst


def _augmentation_config(gc: dict, tail_enabled: bool) -> AugmentationConfig:
    """``generation.augmentation`` block: geometric variants (symmetry, deformation)."""
    au = gc.get("augmentation", {}) or {}
    mode = au.get("mode", "tail" if tail_enabled else "off")
    if mode == "tail" and not tail_enabled:
        mode = "off"
    return AugmentationConfig(
        mode=mode, symmetry=au.get("symmetry", "auto"), warp=au.get("warp", "uniform"),
        warp_scale_cells=au.get("warp_scale_cells"), warp_amplitude_cells=au.get("warp_amplitude_cells"),
        jacobian_bound=float(au.get("jacobian_bound", 2.0)))


def step_generation(cfg: dict, model, df_typed, store, da, out_dir: Path,
                    prov: ProvenanceRecorder):
    """Generate one realization (default) or an N-member ensemble.

    Returns (synths, cubes, match_dfs) as lists (length 1 when members=1).
    """
    gc = cfg.get("generation", {}) or {}
    start = require(cfg, "generation.start_time")
    end = require(cfg, "generation.end_time")
    seed = int(gc.get("seed", 0))
    members = max(1, int(gc.get("members", 1)))

    rc = gc.get("retrieval", {}) or {}
    features = list(rc.get("features", [
        "duration_hours", "total_volume", "peak_intensity",
        "mean_intensity", "wet_area_mean",
    ]))
    feature_weights = rc.get("feature_weights")
    if feature_weights is not None:
        feature_weights = {str(k): float(v) for k, v in feature_weights.items()}
    retrieval_cfg = RetrievalConfig(
        match_event_type=bool(rc.get("match_event_type", True)),
        month_window=rc.get("month_window", 2),
        duration_window=rc.get("duration_window"),
        features=features,
        feature_weights=feature_weights,
    )
    prov.record_resolved("retrieval", retrieval_cfg)
    index = build_retrieval_index(df_typed, retrieval_cfg)
    top_k = int(rc.get("top_k", 5))
    strategy = rc.get("selection_strategy", "weighted_random")
    instantiator = _build_instantiator(gc, df_typed, store, index, retrieval_cfg, da, prov)
    isum = instantiator.summary()
    log.info(
        "[5/7] Retrieval index over %d events (match_type=%s month_window=%s top_k=%d "
        "strategy=%s); generating %d member(s) %s -> %s",
        len(df_typed), retrieval_cfg.match_event_type, retrieval_cfg.month_window,
        top_k, strategy, members, start, end,
    )
    if isum["tail_rule"]:
        t = isum["tail_rule"]
        log.info("[5/7] Tail rule ON: u=%.3f (q=%.3f), %d exceedances -> %d declustered "
                 "(run %.0f h, theta=%s), k=%d, max distance %.2f",
                 t["threshold"], t["threshold_quantile"], t["n_exceedances"], t["pool_size"],
                 t["decluster_hours"], t["extremal_index"], t["k"], t["max_distance"])
    else:
        log.info("[5/7] Tail rule off: every token takes its %s analog", strategy)
    tp = isum["transposition"]
    if tp["mode"] != "off":
        if tp["radius_mode"] == "domain":
            radius = "whole domain"
        elif tp["radius_mode"] == "footprint":
            radius = "%.2f x footprint radius, %.0f-%.0f km" % (
                tp["radius_factor_tail"], tp["radius_min_km"], tp["radius_max_km"])
        else:
            radius = "fixed %.0f km" % tp["radius_km_tail"]
        clim = {"multiplier": "C(dest)/C(origin) multiplier",
                "tolerance": "|dlnC| <= %.3f" % tp["climatology_tolerance"],
                "off": "ignored"}[tp["climatology"]]
        log.info("[5/7] Transposition %s: candidates %s, placement %s, retained >= %.2f, "
                 "climatology %s, mask %s", tp["mode"], radius, tp["placement"],
                 tp["min_retained_volume"], clim, tp["mask"])
    au = isum["augmentation"]
    if au["mode"] != "off":
        log.info("[5/7] Geometric variants %s: symmetry %s, deformation %s", au["mode"],
                 au["symmetry"], au["warp"])

    pp = gc.get("postprocess", {}) or {}
    pp_cfg = PostprocessConfig(
        clip_min=float(pp.get("clip_min", 0.0)),
        clip_max=pp.get("clip_max"),
        small_value_threshold=float(pp.get("small_value_threshold", 1e-4)),
    )

    prov.record_resolved("postprocess", pp_cfg)
    prov.record_resolved("generation", {
        "start_time": str(start), "end_time": str(end), "members": members,
        "base_seed": seed, "top_k": top_k, "selection_strategy": strategy,
        "retrieval_features": features,
    })
    member_seeds = [seed + m * 100003 for m in range(members)]
    prov.record_seeds(base_seed=seed, seed_stride=100003, member_seeds=member_seeds,
                      note="member m uses base_seed + m*100003; token selection uses "
                           "member_seed + token_index")

    cubes, synths, match_dfs, transforms = [], [], [], []
    for m in range(members):
        seed_m = member_seeds[m]
        cube, synth, match_df, tinfo = _generate_member(
            model, instantiator, start, end, seed_m,
        )
        if cube is None:
            log.warning("[6/7] member %d/%d produced no usable events; skipped", m + 1, members)
            continue
        cube = postprocess_generated_cube(cube, pp_cfg)
        cubes.append(cube)
        synths.append(synth)
        match_dfs.append(match_df)
        transforms.extend(tinfo)
        if members > 1:
            log.info("[6/7] member %d/%d: %d events, wet=%dh, mean=%.4f",
                     m + 1, members, len(synth),
                     int((cube.mean(dim=["y", "x"]) > 0).sum()), float(cube.mean()))

    if not cubes:
        raise RuntimeError(
            "Generation failed: no member could be generated. "
            "Check retrieval coverage and event_slices integrity."
        )

    # Realized instantiation transforms: how much the retrieved analogs were
    # actually altered, measured rather than asserted; plus the source
    # diversity (distinct / effective number of observed storms behind the
    # tail tokens, self-match rate) and the shift statistics.
    istats = summarize_instantiation(transforms)
    tstats = istats["transform"]
    (out_dir / "transform_stats.json").write_text(
        json.dumps(istats, indent=2, default=str) + "\n", encoding="utf-8")
    pd.DataFrame(transforms).to_csv(str(out_dir / "transform_records.csv"), index=False)
    prov.measure("realized_instantiation_transform", tstats)
    prov.measure("instantiation_sources_and_shifts",
                 {k: v for k, v in istats.items() if k != "transform"})
    if istats.get("tail"):
        st = istats["sources"]["tail"]
        log.info("[6/7] Tail tokens: %d (%.1f%%) from %d distinct observed storms (N_eff %.1f), "
                 "self-match %.1f%%", istats["tail"]["n_tail_tokens"],
                 100 * istats["tail"]["frac_tail"], st["n_distinct_selected"],
                 st["n_eff_selected"], 100 * st["self_match_frac"])
    if istats.get("augmentation", {}).get("n_augmented"):
        ag = istats["augmentation"]
        log.info("[6/7] Variants: %d tokens, symmetries %s, deformation median %.2f cells "
                 "(largest admissible median %.2f; Jacobian %.2f-%.2f)", ag["n_augmented"],
                 ag["symmetry_counts"], ag["warp_amplitude_cells"]["median"],
                 ag["warp_amplitude_max_cells"]["median"], ag["warp_jacobian"]["min"],
                 ag["warp_jacobian"]["max"])
    if istats.get("shift", {}).get("all", {}).get("n_eligible"):
        sh = istats["shift"]["all"]
        log.info("[6/7] Shifts: %d of %d eligible tokens moved, median %.1f km (reach median "
                 "%.1f km), retained >= %.2f", sh["n_moved"], sh["n_eligible"],
                 sh["shift_km"].get("median", 0.0), sh.get("reach_km", {}).get("median", 0.0),
                 sh["retained"].get("min", 1.0))
    if tstats.get("n_tokens"):
        log.info(
            "[6/7] Transform: alpha median %.4f [%.3f, %.3f], within 1%% for %.1f%% of "
            "%d tokens; duration ratio 1.0 for %.1f%%; cap hit %.2f%%",
            tstats["alpha"]["median"], tstats["alpha"]["p05"], tstats["alpha"]["p95"],
            100 * tstats["alpha_frac_within_1pct"], tstats["n_tokens"],
            100 * tstats["duration_frac_unity"], 100 * tstats["alpha_frac_clipped"],
        )

    # Representative single-member artifacts (first member) for inspection
    synths[0].to_csv(str(out_dir / "sampled_sequence.csv"), index=False)
    match_dfs[0].to_csv(str(out_dir / "retrieval_matches.csv"), index=False)
    cubes[0].to_dataset(name="precip").to_netcdf(str(out_dir / "generated_cube.nc"))
    log.info(
        "[6/7] Generation: %d member(s); representative cube shape=%s, wet=%dh/%dh, mean=%.4f",
        len(cubes), tuple(cubes[0].shape),
        int((cubes[0].mean(dim=["y", "x"]) > 0).sum()),
        cubes[0].sizes["time"], float(cubes[0].mean()),
    )
    for name, role in [("generated_cube.nc", "synthetic-cube"),
                       ("sampled_sequence.csv", "sampled-event-sequence"),
                       ("retrieval_matches.csv", "retrieval-matches"),
                       ("transform_stats.json", "realized-transform-statistics"),
                       ("transform_records.csv", "realized-transform-records")]:
        prov.record_output(out_dir / name, role=role)
    return synths, cubes, match_dfs


def step_evaluation(cfg: dict, da, cubes, df_typed, synths, out_dir: Path,
                    prov: ProvenanceRecorder):
    ec = cfg.get("evaluation", {}) or {}
    if not ec.get("enabled", True):
        log.info("[7/7] Evaluation: disabled in config; skipping")
        return None

    eval_dir = out_dir / "evaluation"
    eval_dir.mkdir(parents=True, exist_ok=True)
    threshold = float(ec.get("threshold", 0.1))
    prov.record_resolved("evaluation", {
        "enabled": True, "threshold": threshold,
        "mode": "ensemble" if len(cubes) > 1 else "single",
        "figures": bool(ec.get("figures", True)),
        "obs_window": ec.get("obs_window") or None,
    })

    # ── Ensemble mode: compare the whole ensemble to the full climatology ──
    if len(cubes) > 1:
        log.info("[7/7] Evaluation: ensemble of %d members vs full observed climatology",
                 len(cubes))
        sim_cats = []
        for s in synths:
            sc = s.copy()
            if "total_volume" not in sc.columns:
                sc["total_volume"] = float(df_typed["total_volume"].mean())
            sim_cats.append(sc)
        report = compute_ensemble_metrics(
            da, cubes, threshold=threshold,
            obs_catalog=df_typed, sim_catalogs=sim_cats,
        )
        (eval_dir / "ensemble_metrics.json").write_text(
            json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")
        n_fig = 0
        if ec.get("figures", True):
            try:
                import ensemble_report
                written = ensemble_report.write_report(report, eval_dir, figures=True)
                n_fig = len(written.get("figures") or [])
            except Exception as e:
                log.warning("[7/7] ensemble_report skipped (%s); ensemble_metrics.json still written", e)
        log.info("[7/7] Evaluation: ensemble_metrics.json + %d figures written to %s",
                 n_fig, eval_dir)
        prov.record_output(eval_dir / "ensemble_metrics.json", role="ensemble-metrics")
        return {"mode": "ensemble", "n_members": len(cubes), "n_figures": n_fig}

    # ── Single-realization mode (original behaviour) ──────────────────────
    cube = cubes[0]
    synth = synths[0]
    win = ec.get("obs_window") or {}
    obs_start = win.get("start")
    obs_end = win.get("end")
    if not obs_start or not obs_end:
        raise ValueError(
            "evaluation.enabled is true but evaluation.obs_window.start / end "
            "are not specified in the config."
        )

    log.info("[7/7] Evaluation: obs window %s -> %s vs generated cube",
             obs_start, obs_end)
    obs_subset = da.sel(time=slice(obs_start, obs_end))
    if obs_subset.sizes.get("time", 0) == 0:
        raise ValueError(
            f"Observed slice is empty for {obs_start} -> {obs_end}. "
            f"Dataset covers {str(da.time.min().values)} -> "
            f"{str(da.time.max().values)}."
        )

    acf_max_lag = int(ec.get("acf_max_lag", 48))

    dist_metrics = None
    ev_metrics = None
    spat_metrics = None

    if ec.get("include_distribution", True):
        dist_metrics = compute_distribution_metrics(
            obs_subset, cube, threshold=threshold, acf_max_lag=acf_max_lag,
        )
    if ec.get("include_event", True):
        sim_catalog = synth.copy()
        if "total_volume" not in sim_catalog.columns:
            sim_catalog["total_volume"] = float(df_typed["total_volume"].mean())
        if "season" not in sim_catalog.columns:
            sim_catalog["season"] = sim_catalog["start_time"].apply(
                lambda t: MONTH_TO_SEASON[pd.Timestamp(t).month]
            )
        obs_months = pd.to_datetime(obs_subset.time.values).month.unique().tolist()
        obs_catalog = df_typed[df_typed["month"].isin(obs_months)]
        if len(obs_catalog) == 0:
            log.warning(
                "[7/7] Evaluation: no observed events in obs_window months %s; "
                "falling back to full historical catalog.", obs_months,
            )
            obs_catalog = df_typed
        ev_metrics = compute_event_metrics(obs_catalog, sim_catalog)
    if ec.get("include_spatial", True):
        spat_metrics = compute_spatial_metrics(obs_subset, cube)

    eval_report = build_evaluation_report(
        distribution=dist_metrics, event=ev_metrics, spatial=spat_metrics,
    )
    eval_files = eval_report.save(str(eval_dir))

    log.info("[7/7] Evaluation: %d charts written to %s",
             len(eval_report.charts), eval_dir)
    return {
        "mode": "single",
        "obs_window": [obs_start, obs_end],
        "n_charts": len(eval_report.charts),
        "n_files": len(eval_files),
        "wet_fraction_obs": (dist_metrics or {}).get("wet_fraction", {}).get("obs"),
        "wet_fraction_sim": (dist_metrics or {}).get("wet_fraction", {}).get("sim"),
    }


# ── Optional step: areal-extreme extrapolation (peaks-over-threshold + synthesis) ──
def step_areal_evt(cfg: dict, da, df_cat, store, out_dir: Path,
                   prov: ProvenanceRecorder):
    """Optional: extrapolate areal (domain-mean) extremes beyond the record with a
    peaks-over-threshold GPD tail, and synthesize a set of T-year areal storm
    fields from the declustered tail pool (shifted under the climatological
    constraint, then coherently rescaled to the return level)."""
    ae = cfg.get("areal_evt", {}) or {}
    if not ae.get("enabled", False):
        return None
    d = int(ae.get("duration_hours", 24))
    q = float(ae.get("threshold_q", 0.95))
    rps = tuple(int(x) for x in ae.get("return_periods", [2, 10, 50, 100, 500, 1000]))
    design_T = tuple(int(x) for x in ae.get("design_return_periods", [100, 1000]))
    min_years = int(ae.get("min_years", 8))
    n_templates = int(ae.get("n_templates", 20))
    max_scale = float(ae.get("max_scale", 2.0))
    transpose = bool(ae.get("transpose", True))
    write_fields = bool(ae.get("write_fields", True))
    seed = int(ae.get("seed", 0))
    prov.record_resolved("areal_evt", {
        "enabled": True, "duration_hours": d, "threshold_q": q,
        "return_periods": list(rps), "design_return_periods": list(design_T),
        "min_years": min_years, "n_templates": n_templates, "max_scale": max_scale,
        "transpose": transpose, "seed": seed,
    })
    if d != 24:
        log.warning("[areal-evt] duration_hours=%d: the POT is fitted to the %d-h peaks, but the "
                    "tail pool and the design templates use the catalog's 24-h magnitude "
                    "(%s); set duration_hours: 24 for a fully consistent run.", d, d,
                    PEAK_AREAL_COLUMN)

    m = np.nan_to_num(da.mean(dim=["y", "x"]).values.astype(float), nan=0.0)
    t = pd.to_datetime(da["time"].values).to_numpy()
    yrs = pd.to_datetime(da["time"].values).year.to_numpy()
    n_years = int(len(np.unique(yrs)))
    if n_years < min_years:
        log.warning("[areal-evt] record spans only %d year(s); need >=%d to estimate an annual "
                    "exceedance rate for return-level extrapolation. Skipping (set "
                    "areal_evt.min_years lower to force, but the return levels will be unreliable).",
                    n_years, min_years)
        res = {"status": "skipped_too_few_years", "n_years": n_years, "min_years": min_years}
        (out_dir / "areal_evt.json").write_text(json.dumps(res, indent=2) + "\n")
        return res
    log.info("[areal-evt] POT on per-event peak-%dh areal accumulation (q=%.3f, %d years)",
             d, q, n_years)

    peaks = per_event_peaks(m, t, df_cat, d)
    event_years = pd.to_datetime(df_cat["start_time"]).dt.year.to_numpy()
    fit = fit_pot(peaks, q, n_years)
    if fit is None:
        log.warning("[areal-evt] too few exceedances over the threshold to fit a GPD tail "
                    "(need >=10); skipping. Lower areal_evt.threshold_q or use more data.")
        res = {"status": "skipped_insufficient_exceedances", "n_events": int(len(peaks))}
        (out_dir / "areal_evt.json").write_text(json.dumps(res, indent=2) + "\n")
        return res
    u, xi, sigma, lam = fit
    obs_record = float(peaks.max())
    ci = bootstrap_ci(peaks, event_years, q, rps, n_boot=400)
    sweep = threshold_sweep(peaks, n_years)
    amax = np.array([rolling_sum(m[yrs == y], d).max() for y in np.unique(yrs)])
    g_loc, g_scale = gumbel_r.fit(amax)
    return_levels = {int(T): {
        "pot": rl_from_pot(u, xi, sigma, lam, T),
        "ci90": ci[int(T)],
        "obs_gumbel": float(gumbel_r.ppf(1.0 - 1.0 / T, loc=g_loc, scale=g_scale)),
    } for T in rps}

    synth = {}
    obs_max_cell = float(np.nan_to_num(da.values, nan=0.0).max())
    try:
        pool = build_tail_pool(df_cat, TailConfig(threshold_quantile=q))
        gc = cfg.get("generation", {}) or {}
        tp = gc.get("transposition", {}) or {}
        tcfg = TranspositionConfig(
            mode="tail" if transpose else "off",
            placement=tp.get("placement", "uniform"),
            climatology=tp.get("climatology", "multiplier"),
            multiplier_bound=tp.get("multiplier_bound"),
            radius_mode=tp.get("radius_mode", "domain"),
            radius_factor_tail=float(tp.get("radius_factor_tail", 0.5)),
            radius_factor_all=float(tp.get("radius_factor_all", 0.2)),
            footprint_fraction=float(tp.get("footprint_fraction", 0.5)),
            radius_min_km=float(tp.get("radius_min_km", 20.0)),
            radius_min_km_all=float(tp.get("radius_min_km_all", 20.0)),
            radius_max_km=float(tp.get("radius_max_km", 100.0)),
            radius_km_tail=float(tp.get("radius_km_tail", 50.0)),
            radius_km_all=float(tp.get("radius_km_all", 20.0)),
            coords=tp.get("coords", "degrees"),
            min_retained_volume=float(tp.get("min_retained_volume", 0.85)),
            climatology_tolerance=float(np.log(float(tp.get("climatology_tolerance_factor", 1.3)))),
            climatology_smoothing=float(tp.get("climatology_smoothing", 2.0)),
            anchor=tp.get("anchor", "centroid"), fill=tp.get("fill", "reflect"))
        mask = build_climatology_mask_from_record(da, tcfg) if transpose else None
        log.info("[areal-evt] tail pool: %d exceedances -> %d declustered templates (run %.0f h)",
                 pool.n_exceedances, pool.size, pool.decluster_hours)
        for T in design_T:
            target = rl_from_pot(u, xi, sigma, lam, T)
            fields: list = []
            recs, maps, summary = synthesize_design_storms(
                pool, store.event_paths, target,
                DesignStormConfig(n_templates=n_templates, max_scale=max_scale, seed=seed,
                                  selection=ae.get("selection", "farthest")),
                transposition=tcfg, mask=mask, obs_max_cell=obs_max_cell,
                augmentation=(_augmentation_config(gc, True) if ae.get("augment", True)
                              else AugmentationConfig(mode="off")),
                fields=fields if write_fields else None)
            np.savez_compressed(out_dir / f"areal_evt_templates_{T}yr.npz",
                                depth=np.stack(maps), y=da["y"].values, x=da["x"].values,
                                event_id=np.array([r["event_id"] for r in recs]))
            pd.DataFrame(recs).to_csv(str(out_dir / f"areal_evt_templates_{T}yr.csv"), index=False)
            if write_fields:
                fdir = out_dir / f"areal_evt_fields_{T}yr"
                fdir.mkdir(exist_ok=True)
                for k, f in enumerate(fields):
                    f.to_dataset(name="precip").to_netcdf(str(fdir / f"template_{k:02d}.nc"))
            synth[int(T)] = {"target_areal": float(target), "summary": summary, "templates": recs}
            log.info("[areal-evt] %d-yr design set: %d templates from %d distinct storms "
                     "(N_eff %.1f), %d shifted, factor %.2f-%.2f", T, summary["n_templates"],
                     summary["n_distinct_sources"], summary["n_eff_sources"], summary["n_shifted"],
                     summary["scale_factor"]["min"], summary["scale_factor"]["max"])
            for name in [f"areal_evt_templates_{T}yr.npz", f"areal_evt_templates_{T}yr.csv"]:
                prov.record_output(out_dir / name, role="areal-evt-design-templates")
    except Exception as e:
        log.warning("[areal-evt] field synthesis skipped (%s)", e)

    res = {"duration_hours": d, "threshold_q": q, "u": u, "gpd_xi": xi, "gpd_sigma": sigma,
           "lambda_per_year": lam, "obs_record_areal": obs_record,
           "return_levels": return_levels, "threshold_sweep": sweep, "field_synthesis": synth}
    (out_dir / "areal_evt.json").write_text(json.dumps(res, indent=2, default=float) + "\n")
    r1k = return_levels.get(1000, {})
    log.info("[areal-evt] RL(1000)=%.1f (record %.1f), 5-95%% CI %s; wrote areal_evt.json + %d design set(s)",
             r1k.get("pot", float("nan")), obs_record, r1k.get("ci90"), len(synth))
    return res


def run(cfg: dict, out_dir: Path, prov: ProvenanceRecorder) -> dict:
    summary: dict[str, Any] = {}

    with prov.action("io", step="1/7"):
        da, profile, zarr_path = step_io(cfg, out_dir, prov)
    summary["io"] = {
        "shape": list(da.shape),
        "time_range": [profile.time_start, profile.time_end],
        "missing_ratio": profile.missing_ratio,
        "normalized_zarr": zarr_path,
    }

    with prov.action("event-extraction", step="2/7") as a:
        catalog, df_cat, store = step_events(cfg, da, out_dir, prov)
        a["n_events"] = len(catalog)
    summary["events"] = {
        "n_events": len(catalog),
        "n_slices": len(store.event_paths),
    }

    with prov.action("event-typing", step="3/7") as a:
        df_typed = step_states(cfg, df_cat, out_dir, prov)
        a["n_types"] = int(df_typed["event_type"].nunique())
    summary["states"] = {"n_types": int(df_typed["event_type"].nunique())}

    with prov.action("model-fit", step="4/7") as a:
        model = step_model(cfg, df_typed, out_dir, prov)
        a["n_states"] = model.n_states
    summary["model"] = {"n_states": model.n_states}

    with prov.action("generation", step="5-6/7") as a:
        synths, cubes, match_dfs = step_generation(cfg, model, df_typed, store, da,
                                                   out_dir, prov)
        a["n_members"] = len(cubes)
    summary["generation"] = {
        "n_members": len(cubes),
        "n_sampled_events": len(synths[0]),
        "cube_shape": list(cubes[0].shape),
        "cube_mean": float(cubes[0].mean()),
    }

    with prov.action("evaluation", step="7/7"):
        eval_summary = step_evaluation(cfg, da, cubes, df_typed, synths, out_dir, prov)
    if eval_summary is not None:
        summary["evaluation"] = eval_summary

    with prov.action("areal-extreme-extrapolation", step="optional"):
        evt_summary = step_areal_evt(cfg, da, df_cat, store, out_dir, prov)
    if evt_summary is not None:
        summary["areal_evt"] = evt_summary
        prov.record_output(out_dir / "areal_evt.json", role="areal-evt-results")

    return summary


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Run the full RainForge end-to-end pipeline from a YAML config. "
            "All artifacts and a pipeline.log are written to the output directory."
        ),
    )
    parser.add_argument(
        "--config", "-c", type=Path,
        help="Path to the YAML config file (required unless --verify is given).",
    )
    parser.add_argument(
        "--output", "-o", type=Path, default=None,
        help="Output directory (overrides output.dir in the config).",
    )
    parser.add_argument(
        "--verify", type=Path, default=None, metavar="PROVENANCE_JSON",
        help="Do not run the pipeline. Instead re-check a previous run's "
             "provenance.json against the current files, code and environment, "
             "and report what has drifted. Exit code 0 if everything matches.",
    )
    args = parser.parse_args()

    if args.verify is not None:
        if not args.verify.exists():
            sys.stderr.write(f"ERROR: provenance file not found: {args.verify}\n")
            return 2
        try:
            report = verify(args.verify)
        except Exception as e:
            sys.stderr.write(f"ERROR: could not verify {args.verify}: {e}\n")
            return 2
        print(format_verify_report(report))
        return 0 if report["ok"] else 1

    if args.config is None:
        sys.stderr.write("ERROR: --config is required (or use --verify).\n")
        return 2
    if not args.config.exists():
        sys.stderr.write(f"ERROR: config file not found: {args.config}\n")
        return 2
    try:
        cfg = load_config(args.config)
    except Exception as e:
        sys.stderr.write(f"ERROR: failed to parse config {args.config}: {e}\n")
        return 2

    if args.output is not None:
        out_dir = args.output
    else:
        try:
            out_dir = Path(require(cfg, "output.dir"))
        except KeyError as e:
            sys.stderr.write(f"ERROR: {e}. Provide output.dir in config or pass --output.\n")
            return 2
    out_dir = out_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    log_path = setup_logging(out_dir)

    log.info("=" * 70)
    log.info("RainForge end-to-end pipeline")
    log.info("=" * 70)
    log.info("Config:  %s", args.config.resolve())
    log.info("Output:  %s", out_dir)
    log.info("Log:     %s", log_path)

    try:
        (out_dir / "config_used.yaml").write_text(
            yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True),
            encoding="utf-8",
        )
    except Exception as e:
        log.warning("Could not write config_used.yaml: %s", e)

    prov = ProvenanceRecorder(out_dir, tool="scripts/run_pipeline.py")
    prov.record_config_as_given(cfg, args.config)
    prov.record_input(args.config, role="config")
    prov.record_output(out_dir / "config_used.yaml", role="config-copy")

    summary: dict = {"config_path": str(args.config.resolve())}
    try:
        result = run(cfg, out_dir, prov)
        summary.update(result)
        summary["status"] = "ok"
        (out_dir / "pipeline_summary.json").write_text(
            json.dumps(summary, indent=2, default=str) + "\n",
            encoding="utf-8",
        )
        prov.record_output(out_dir / "pipeline_summary.json", role="run-summary")
        prov.record_output(out_dir / "pipeline.log", role="run-log", hash_content=False)
        prov_path = prov.finalize(status="ok")
        log.info("Pipeline completed successfully.")
        log.info("Summary written to %s", out_dir / "pipeline_summary.json")
        log.info("Provenance written to %s (+ PROVENANCE.md)", prov_path)
        log.info("Verify later with: python scripts/run_pipeline.py --verify %s", prov_path)
        return 0
    except Exception as e:
        log.error("Pipeline FAILED: %s", e)
        log.error("Traceback:\n%s", traceback.format_exc())
        summary["status"] = "failed"
        summary["error"] = str(e)
        summary["error_type"] = type(e).__name__
        try:
            (out_dir / "pipeline_summary.json").write_text(
                json.dumps(summary, indent=2, default=str) + "\n",
                encoding="utf-8",
            )
        except Exception:
            pass
        try:
            prov.finalize(status="failed", error=f"{type(e).__name__}: {e}")
        except Exception:
            pass
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
