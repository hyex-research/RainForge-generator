#!/usr/bin/env python
"""Pre-X7 checks of the baselines.py (X4) and expA_domain_size.py changes.

Naive resampling, Saudi, 3 members (x7_cost/naive_check/, commands.txt):
  old_m3 (b693684) vs new_m3 (current default): every value equal -> the new options leave
  the default run unchanged; new_m3 vs new_m3_save: --save-members does not move the draws.
  cv1_m3: a withheld-period fold (Amazon fold 1) runs, scores against the held-out years and
  writes the member store.
ARF members (x7_cost/arf_check/): expA_domain_size.py metrics regenerates the official Saudi R3
members exactly (r3.log); the R4 members are rejected at member 0 (negative control).
Output: audit/revision/x7_cost/naive_check.json
"""
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
N = ROOT / "audit/revision/x7_cost/naive_check"
A = ROOT / "audit/revision/x7_cost/arf_check"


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


def compare(x, y):
    fa = flat(json.loads((N / x / "ensemble_metrics.json").read_text()))
    fb = flat(json.loads((N / y / "ensemble_metrics.json").read_text()))
    diff = [k for k in fa.keys() & fb.keys() if not same(fa[k], fb[k])]
    res = {"a": x, "b": y, "leaves": len(fa), "only_a": len(fa.keys() - fb.keys()),
           "only_b": len(fb.keys() - fa.keys()), "differing": len(diff)}
    res["identical"] = res["only_a"] == res["only_b"] == res["differing"] == 0
    return res


out = {"old_vs_new_default": compare("old_m3", "new_m3"),
       "new_vs_save_members": compare("new_m3", "new_m3_save")}
cv = json.loads((N / "cv1_m3" / "ensemble_metrics.json").read_text())
z = np.load(N / "cv1_m3" / "hourly.npz")
log = (N / "cv.log").read_text()
out["cv_fold_naive"] = {
    "independent_reference": cv.get("independent_reference"),
    "scores_scope": cv.get("scores_scope"),
    "n_members": cv["n_members"],
    "member_store_members": z["members"].tolist(),
    "gap_line": next((ln for ln in log.splitlines() if ln.startswith("[gaps]")), None),
}
m = json.loads((A / "metrics_3deg.json").read_text())
neg = (A / "r4_negative_control.log").read_text().strip().splitlines()[-1]
out["arf_member_check"] = {
    "r3_members_regenerated_identically": m["members_checked_against"] is not None,
    "members_checked": m["members"], "reference": m["members_checked_against"],
    "r4_negative_control": neg,
}
out["pass"] = (out["old_vs_new_default"]["identical"] and out["new_vs_save_members"]["identical"]
               and bool(out["cv_fold_naive"]["independent_reference"])
               and out["cv_fold_naive"]["member_store_members"] == [0, 1, 2]
               and out["arf_member_check"]["r3_members_regenerated_identically"]
               and "differs" in neg)
(ROOT / "audit/revision/x7_cost/naive_check.json").write_text(json.dumps(out, indent=1) + "\n")
print(json.dumps(out, indent=1))
