#!/usr/bin/env python
"""Bootstrap a RainForge project from a raw NetCDF/Zarr file.

Builds every artifact the ensemble evaluation needs, in order:

    raw .nc  ->  normalized.zarr
             ->  event catalog  +  event store (per-event Zarr slices)
             ->  typed catalog (KMeans event types)

After this, run the ensemble generation + evaluation with the existing
``scripts/ensemble_eval.py`` (or pass ``--run-ensemble`` to chain it here).

Usage
-----
    python scripts/bootstrap_project.py \
        --raw data/raw/baysh_datacube_hourly.nc \
        --var precipitation --time time --y lat --x lon --unit mm/h

    # build AND immediately run a 30-member ensemble eval + report:
    python scripts/bootstrap_project.py --raw data/raw/baysh_datacube_hourly.nc \
        --var precipitation --y lat --x lon --run-ensemble --members 30
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import uuid
from pathlib import Path

from rainforge_core.events import EventExtractionConfig, build_event_store, extract_events
from rainforge_core.io import DimMapping, NormalizeConfig, load_dataset, normalize_dataset
from rainforge_core.io.writer import save_project_dataset
from rainforge_core.states import ClusterTypeConfig, assign_event_types_cluster

CATALOG_NAME = "event_catalog_with_types_v001.parquet"
STORE_NAME = "event_store_v001"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", required=True, type=Path, help="raw .nc / .zarr file")
    ap.add_argument("--var", default="precipitation", help="precip variable name")
    ap.add_argument("--time", default="time", help="source time dim name")
    ap.add_argument("--y", default="lat", help="source y/lat dim name")
    ap.add_argument("--x", default="lon", help="source x/lon dim name")
    ap.add_argument("--unit", default="mm/h", help="precip unit attribute")
    # event extraction
    ap.add_argument("--threshold", type=float, default=0.1)
    ap.add_argument("--min-duration", type=int, default=1)
    ap.add_argument("--max-gap", type=int, default=2)
    ap.add_argument("--min-volume", type=float, default=0.0)
    ap.add_argument("--wet-fraction", type=float, default=0.0,
                    help="min fraction of wet cells for a timestep to count as wet "
                         "(0.0 = any single wet cell; raise for large/wet domains so "
                         "events are domain-scale, not perpetual)")
    ap.add_argument("--mask-years", default=None, metavar="Y1-Y2",
                    help="set these calendar years (inclusive) to missing before "
                         "extracting events, so the project is trained without them "
                         "(blocked cross-validation). The time axis stays contiguous; "
                         "all-missing hours count as dry, so no event can span the hole.")
    # typing
    ap.add_argument("--n-clusters", type=int, default=6)
    # project location
    ap.add_argument("--projects-root", type=Path, default=Path("projects"))
    ap.add_argument("--project-id", default=None, help="default: random 12-hex")
    # optional chaining
    ap.add_argument("--run-ensemble", action="store_true",
                    help="run scripts/ensemble_eval.py after building")
    ap.add_argument("--members", type=int, default=30)
    ap.add_argument("--year", type=int, default=2020)
    args = ap.parse_args()

    if not args.raw.exists():
        sys.exit(f"Raw file not found: {args.raw}")

    pid = args.project_id or uuid.uuid4().hex[:12]
    project = (args.projects_root / pid).resolve()
    if project.exists():
        sys.exit(f"Project dir already exists: {project}")
    for sub in ["normalized", "events/catalogs", "events/stores",
                "states/catalogs", "generation", "evaluation"]:
        (project / sub).mkdir(parents=True, exist_ok=True)
    print(f"[project] {project}")

    t0 = time.time()

    # ── 1. IO + normalize ────────────────────────────────────────────────
    print(f"[1/4] load + normalize  ({args.raw.name}, var={args.var})")
    da_raw = load_dataset(str(args.raw), variable=args.var,
                          dims=DimMapping(time=args.time, y=args.y, x=args.x))
    da = normalize_dataset(da_raw, NormalizeConfig(unit=args.unit))
    mask_years = None
    if args.mask_years:
        y1, y2 = (int(v) for v in args.mask_years.split("-"))
        mask_years = [y1, y2]
        held = da["time"].dt.year.isin(list(range(y1, y2 + 1)))
        da = da.where(~held)
        print(f"      masked {int(held.sum())} hours of {y1}-{y2} as missing")
    norm_path = save_project_dataset(da, str(project / "normalized"))
    print(f"      normalized.zarr  dims={dict(da.sizes)}  -> {norm_path}")

    # ── 2. Event extraction ──────────────────────────────────────────────
    print(f"[2/4] extract events  (threshold={args.threshold}, "
          f"min_dur={args.min_duration}h, max_gap={args.max_gap}h)")
    catalog = extract_events(da, EventExtractionConfig(
        threshold=args.threshold,
        wet_fraction_threshold=args.wet_fraction,
        min_duration_hours=args.min_duration,
        max_gap_hours=args.max_gap,
        min_total_volume=args.min_volume,
    ))
    df = catalog.to_dataframe()
    print(f"      {len(catalog)} events")
    if len(catalog) < args.n_clusters:
        sys.exit(f"Too few events ({len(catalog)}) for {args.n_clusters} clusters.")

    # ── 3. Event store (per-event Zarr slices) ───────────────────────────
    print(f"[3/4] build event store  ({len(catalog)} slices — this takes a few minutes)")
    store_dir = project / "events" / "stores" / STORE_NAME
    build_event_store(da, catalog, str(store_dir))
    n_slices = len(list(store_dir.glob("event_*.zarr")))
    print(f"      {n_slices} slices -> {store_dir}")

    # ── 4. Event typing (KMeans) ─────────────────────────────────────────
    print(f"[4/4] assign event types  (KMeans, k={args.n_clusters})")
    df_typed, summary = assign_event_types_cluster(
        df, ClusterTypeConfig(n_clusters=args.n_clusters))
    cat_path = project / "states" / "catalogs" / CATALOG_NAME
    df_typed.to_parquet(cat_path, index=False)
    # also save the untyped catalog + cluster summary for reference
    df.to_parquet(project / "events" / "catalogs" / "event_catalog_v001.parquet", index=False)
    (project / "states" / "catalogs" / "cluster_summary_v001.json").write_text(
        json.dumps(summary, indent=2) + "\n")
    print(f"      {df_typed['event_type'].nunique()} types: "
          f"{dict(df_typed['event_type'].value_counts())}")

    # ── Project marker ───────────────────────────────────────────────────
    (project / "project.json").write_text(json.dumps({
        "project_id": pid,
        "source_raw": str(args.raw.resolve()),
        "variable": args.var,
        "dims_source": {"time": args.time, "y": args.y, "x": args.x},
        "n_timesteps": int(da.sizes["time"]),
        "grid": [int(da.sizes["y"]), int(da.sizes["x"])],
        "n_events": int(len(catalog)),
        "n_types": int(df_typed["event_type"].nunique()),
        "mask_years": mask_years,
        "extraction": {
            "threshold": args.threshold, "min_duration_hours": args.min_duration,
            "max_gap_hours": args.max_gap, "min_total_volume": args.min_volume,
            "wet_fraction_threshold": args.wet_fraction,
        },
    }, indent=2) + "\n")

    print(f"\n[done] project built in {time.time()-t0:.0f}s -> {project}")
    eval_cmd = [sys.executable, "scripts/ensemble_eval.py",
                "--project", str(project), "--members", str(args.members),
                "--year", str(args.year)]
    print("\nNext step — ensemble generation + evaluation:")
    print("  " + " ".join(eval_cmd))

    if args.run_ensemble:
        print("\n[--run-ensemble] launching ensemble evaluation ...\n")
        rc = subprocess.run(eval_cmd).returncode
        sys.exit(rc)


if __name__ == "__main__":
    main()
