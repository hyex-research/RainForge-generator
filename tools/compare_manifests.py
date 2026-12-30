#!/usr/bin/env python3
"""Compare the figure/table manifests written by a regeneration with the archived ones.

    python tools/compare_manifests.py ARCHIVED_figure_sources.json NEW_figure_sources.json \
        ARCHIVED_table_sources.json NEW_table_sources.json OUT.json

Copy the archived manifests (paper/v6/audit/*_sources.json) aside before running
fig_paper_v6.py and generate_tables.py, which overwrite them.
For every figure: are the inputs read (paths and SHA-256) the same, and are the output
bytes the same? For the tables: same inputs, and same bytes of every table and
source-data file.
"""
import json
import sys

af, nf, at, nt, out = sys.argv[1:6]
A, N = json.load(open(af)), json.load(open(nf))
res = {"figures": {}, "tables": {}}
for k, v in A.items():
    w = N.get(k)
    if w is None:
        res["figures"][k] = {"regenerated": False}
        continue
    res["figures"][k] = {
        "same_inputs": v["inputs"] == w["inputs"],
        "same_scripts_as_archived_manifest": v["scripts"] == w["scripts"],
        "same_output_bytes": {o: v["outputs"].get(o) == w["outputs"].get(o) for o in v["outputs"]},
    }
TA, TN = json.load(open(at)), json.load(open(nt))
res["tables"] = {
    "same_inputs": TA["inputs"] == TN["inputs"],
    "same_scripts_as_archived_manifest": TA["scripts"] == TN["scripts"],
    "outputs_identical": sum(TA["outputs"][o] == TN["outputs"].get(o) for o in TA["outputs"]),
    "outputs_total": len(TA["outputs"]),
    "outputs_differing": sorted(o for o in TA["outputs"] if TA["outputs"][o] != TN["outputs"].get(o)),
}
json.dump(res, open(out, "w"), indent=1)
for k, v in res["figures"].items():
    print(k, v)
print("tables", res["tables"])
