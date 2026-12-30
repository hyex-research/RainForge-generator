#!/usr/bin/env python
"""Add the tail feature columns to the catalogs of existing projects.

Projects built before ``peak24_areal`` / ``centroid_y`` / ``centroid_x`` existed
in the event extractor get the columns computed from their stored event slices
with exactly the extractor's per-hour summary (``add_tail_features``), so the
values equal what a rebuilt project would contain. Types, event bounds and every
other column are untouched and verified unchanged; the original parquet is kept
under ``<catalog dir>/pre_tail_backup/``.

Usage:
    python scripts/augment_catalogs.py                 # every project with a store
    python scripts/augment_catalogs.py --project projects/saudi_v3
    python scripts/augment_catalogs.py --force         # recompute even if present
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ensemble_eval as E  # noqa: E402
from rainforge_core.events import (  # noqa: E402
    EventExtractionConfig, TAIL_FEATURE_COLUMNS, add_tail_features, has_tail_features)

ROOT = Path(__file__).resolve().parents[1]


def _extract_cfg(project: Path) -> EventExtractionConfig:
    ex = json.loads((project / "project.json").read_text()).get("extraction", {})
    return EventExtractionConfig(
        threshold=ex.get("threshold", 0.1),
        wet_fraction_threshold=ex.get("wet_fraction_threshold", 0.0),
        min_duration_hours=ex.get("min_duration_hours", 1),
        max_gap_hours=ex.get("max_gap_hours", 2),
        min_total_volume=ex.get("min_total_volume", 0.0))


def augment_project(project: Path, force: bool) -> dict:
    cfg = _extract_cfg(project)
    paths = E._build_event_paths(project)
    out = {}
    cats = sorted((project / "states" / "catalogs").glob("*.parquet")) + \
        sorted((project / "events" / "catalogs").glob("*.parquet"))
    cache: dict[tuple, pd.DataFrame] = {}
    for cp in cats:
        df = pd.read_parquet(cp)
        if has_tail_features(df) and not force:
            out[str(cp.relative_to(project))] = "already present"
            continue
        key = tuple(df["event_id"].astype(int).tolist())
        if key in cache:
            feats = cache[key]
        else:
            feats = add_tail_features(df[["event_id"]].copy(), paths, cfg, overwrite=True)
            cache[key] = feats
        aug = df.copy()
        for c in TAIL_FEATURE_COLUMNS:
            aug[c] = feats[c].to_numpy()
        # verify: every pre-existing column is unchanged
        for c in df.columns:
            if c in TAIL_FEATURE_COLUMNS:
                continue
            a, b = df[c], aug[c]
            same = (a.equals(b) or np.array_equal(a.to_numpy(), b.to_numpy()))
            if not same:
                raise SystemExit(f"column {c} changed while augmenting {cp}; aborting")
        # Backup goes into a SUBDIRECTORY: the loaders glob "*.parquet" in the
        # catalog directory and take the last name in sorted order, so a backup
        # beside the catalog would be picked up instead of the catalog.
        bak_dir = cp.parent / "pre_tail_backup"
        bak_dir.mkdir(exist_ok=True)
        bak = bak_dir / cp.name
        if not bak.exists():
            cp.replace(bak)
        aug.to_parquet(cp, index=False)
        u = float(np.nanquantile(aug["peak24_areal"], 0.95))
        out[str(cp.relative_to(project))] = (f"{len(aug)} events, u95={u:.2f} mm, "
                                             f"n>u={int((aug['peak24_areal'] > u).sum())}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project", type=Path, action="append", default=None)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    if args.project:
        projects = [p.resolve() for p in args.project]
    else:
        projects = sorted(p for p in (ROOT / "projects").iterdir()
                          if (p / "project.json").exists() and (p / "events" / "stores").exists())
    for proj in projects:
        t0 = time.time()
        try:
            res = augment_project(proj, args.force)
        except SystemExit:
            raise
        except Exception as exc:  # report and continue with the next project
            print(f"[{proj.name}] FAILED: {exc}", flush=True)
            continue
        for k, v in res.items():
            print(f"[{proj.name}] {k}: {v}", flush=True)
        print(f"[{proj.name}] done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
