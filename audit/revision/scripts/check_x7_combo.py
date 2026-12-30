#!/usr/bin/env python
"""Compare the pre-X7 combination runs (run_x7_combo_check.sh).

full_<dom> vs ref_<dom>: every value equal.
core_<dom> vs ref_<dom>: every kept value equal; the values it lacks are all
spatial-structure / continuity diagnostics.
Not compared: provenance and the core run's scores_scope note.
Output: audit/revision/x7_cost/combo_check.json
"""
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
D = ROOT / "audit/revision/x7_cost/combo"
SPATIAL = ("power_spectrum_rmse", "variogram_rmse", "wet_patch_size_ks", "decorrelation_length_pbias_pct",
           "centroid_displacement_ks", "temporal_increment_ks", "temporal_increment_wasserstein")


def flat(x, p=""):
    if isinstance(x, dict):
        out = {}
        for k, v in x.items():
            if p == "" and k in ("provenance", "scores_scope"):
                continue
            out.update(flat(v, f"{p}/{k}"))
        return out
    if isinstance(x, list):
        out = {}
        for i, v in enumerate(x):
            out.update(flat(v, f"{p}[{i}]"))
        return out
    return {p: x}


def same(a, b):
    return a == b or (isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b))


def spatial(k):
    return k.startswith(("/spatial/", "/continuity/")) or any(k.startswith(f"/scores/{s}/") for s in SPATIAL)


res = {"commit": (D / "commit.txt").read_text().strip(), "reference_commit": (D / "ref_commit.txt").read_text().strip()}
for dom in ("amazon9", "europe6"):
    ref = flat(json.loads((D / f"ref_{dom}/ensemble_metrics.json").read_text()))
    for mode in ("full", "core"):
        new = flat(json.loads((D / f"{mode}_{dom}/ensemble_metrics.json").read_text()))
        diff = [k for k in set(ref) & set(new) if not same(ref[k], new[k])]
        extra = sorted(set(new) - set(ref))
        missing = sorted(set(ref) - set(new))
        bad_missing = [k for k in missing if not (mode == "core" and spatial(k))]
        ok = not diff and not extra and not bad_missing
        res[f"{mode}_{dom}"] = {"compared": len(set(ref) & set(new)), "different": sorted(diff)[:20],
                                "extra": extra[:20], "missing_spatial": len(missing) - len(bad_missing),
                                "missing_other": bad_missing[:20], "verdict": "IDENTICAL" if ok else "DIFFERENT"}
        r = res[f"{mode}_{dom}"]
        print(f"{mode}_{dom}: compared {r['compared']}, different {len(diff)}, extra {len(extra)}, "
              f"missing spatial {r['missing_spatial']}, missing other {len(bad_missing)} -> {r['verdict']}")
(ROOT / "audit/revision/x7_cost/combo_check.json").write_text(json.dumps(res, indent=2, default=str))
