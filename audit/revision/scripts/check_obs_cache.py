#!/usr/bin/env python
"""Verify the observed-side cache: a full 100-member run with the cache must reproduce the
official run without it (runs/saudi_R3, computed at commit 81171b4 + revision diff) exactly.

Every leaf of ensemble_metrics.json is compared (distribution, spatial, continuity, extremes,
event, scores, instantiation, ...), except fields that describe the run itself:
provenance, generation timing text and the command line.
Output: audit/revision/x7_cost/obs_cache_check.json
"""
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
A = ROOT / "audit/revision/runs/saudi_R3/ensemble_metrics.json"
B = ROOT / "audit/revision/x7_cost/pilots/verify_saudi_R3_cache/ensemble_metrics.json"
SKIP = {"provenance"}
# ModelConfig fields added after the official run (R5/R6/R7 options). In the official run they did
# not exist; the cached run must carry them at the values that leave the R3 sampler unchanged.
LATER_FIELDS = {
    "/model_config/timing": "align",
    "/model_config/snap_rule": "nearest",
    "/model_config/snap_min_dry_hours": 13.0,
    "/model_config/snap_redraw_max": 10,
    "/model_config/phase_min_pool": 10,
}
for i, w in enumerate((0, 1, 2, 3, 4, 6)):
    LATER_FIELDS[f"/model_config/phase_windows_h[{i}]"] = w


def flat(x, p=""):
    if isinstance(x, dict):
        out = {}
        for k, v in x.items():
            if p == "" and k in SKIP:
                continue
            out.update(flat(v, f"{p}/{k}"))
        return out
    if isinstance(x, list):
        out = {}
        for i, v in enumerate(x):
            out.update(flat(v, f"{p}[{i}]"))
        return out
    return {p: x}


a, b = flat(json.loads(A.read_text())), flat(json.loads(B.read_text()))
diff, later = [], []
for k in sorted(set(a) | set(b)):
    va, vb = a.get(k, "<missing>"), b.get(k, "<missing>")
    same = (va == vb) or (isinstance(va, float) and isinstance(vb, float) and math.isnan(va) and math.isnan(vb))
    if same:
        continue
    if k in LATER_FIELDS and va == "<missing>" and vb == LATER_FIELDS[k]:
        later.append({"key": k, "cached": vb})
        continue
    diff.append({"key": k, "official": va, "cached": vb})
n_common = len(set(a) & set(b))
res = {"n_leaves_official": len(a), "n_leaves_cached": len(b), "n_common": n_common,
       "n_different": len(diff), "differences": diff[:50],
       "later_config_fields_at_noop_default": later}
(ROOT / "audit/revision/x7_cost/obs_cache_check.json").write_text(json.dumps(res, indent=2, default=str))
print(f"leaves {len(a)} / {len(b)}; common {n_common}; different: {len(diff)}; "
      f"later config fields at no-op default: {len(later)}")
for d in diff[:20]:
    print(d)
print("IDENTICAL" if not diff else "DIFFERENT")
