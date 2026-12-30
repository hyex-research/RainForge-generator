#!/usr/bin/env python
"""Identity checks for the two scoring-cost changes (pre-sorted observed sample, --scores core).

V1  x7_cost/verify2/saudi_R3_core_m100   vs runs/saudi_R3 (official, full scores, no cache, no pre-sort)
    Every leaf of the core run must equal the official leaf. The official leaves missing from the
    core run must all be spatial-structure / continuity diagnostics.
V2  x7_cost/verify2/amazon3_full_m10     vs x7_cost/pilots/amazon3_m10_cache (full scores, no pre-sort)
    Every leaf must be equal.

Not compared: provenance (run description); ModelConfig fields added after the official run, which
must carry their no-op defaults; and the core run's "scores_scope" note.
Output: audit/revision/x7_cost/verify2_check.json
"""
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
X7 = ROOT / "audit/revision/x7_cost"
LATER_FIELDS = {"/model_config/timing": "align", "/model_config/snap_rule": "nearest",
                "/model_config/snap_min_dry_hours": 13.0, "/model_config/snap_redraw_max": 10,
                "/model_config/phase_min_pool": 10}
for i, w in enumerate((0, 1, 2, 3, 4, 6)):
    LATER_FIELDS[f"/model_config/phase_windows_h[{i}]"] = w
SPATIAL_PREFIXES = ("/spatial/", "/continuity/")
SPATIAL_SCORES = ("power_spectrum_rmse", "variogram_rmse", "wet_patch_size_ks",
                  "decorrelation_length_pbias_pct", "centroid_displacement_ks",
                  "temporal_increment_ks", "temporal_increment_wasserstein")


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


def is_spatial(k):
    return k.startswith(SPATIAL_PREFIXES) or any(k.startswith(f"/scores/{s}/") for s in SPATIAL_SCORES)


def compare(ref_path, new_path, allow_missing_spatial):
    a = flat(json.loads(ref_path.read_text()))
    b = flat(json.loads(new_path.read_text()))
    diff, later, missing_spatial, missing_other, extra = [], 0, 0, [], []
    for k in sorted(set(a) | set(b)):
        if k in a and k in b:
            if not same(a[k], b[k]):
                diff.append({"key": k, "reference": a[k], "new": b[k]})
        elif k in b:
            if k in LATER_FIELDS and b[k] == LATER_FIELDS[k]:
                later += 1
            else:
                extra.append(k)
        else:
            if allow_missing_spatial and is_spatial(k):
                missing_spatial += 1
            else:
                missing_other.append(k)
    ok = not diff and not extra and not missing_other
    return {"reference": str(ref_path.relative_to(ROOT)), "new": str(new_path.relative_to(ROOT)),
            "leaves_reference": len(a), "leaves_new": len(b), "compared": len(set(a) & set(b)),
            "different": diff[:30], "n_different": len(diff),
            "missing_spatial_only": missing_spatial, "missing_other": missing_other[:30],
            "extra": extra[:30], "later_config_fields_at_noop_default": later,
            "verdict": "IDENTICAL" if ok else "DIFFERENT"}


res = {
    "V1_core_vs_official": compare(ROOT / "audit/revision/runs/saudi_R3/ensemble_metrics.json",
                                   X7 / "verify2/saudi_R3_core_m100/ensemble_metrics.json", True),
    "V2_presort_full_vs_pilot": compare(X7 / "pilots/amazon3_m10_cache/ensemble_metrics.json",
                                        X7 / "verify2/amazon3_full_m10/ensemble_metrics.json", False),
}
(X7 / "verify2_check.json").write_text(json.dumps(res, indent=2, default=str))
for name, r in res.items():
    print(f"{name}: compared {r['compared']} leaves, different {r['n_different']}, "
          f"missing spatial {r['missing_spatial_only']}, missing other {len(r['missing_other'])}, "
          f"extra {len(r['extra'])} -> {r['verdict']}")
