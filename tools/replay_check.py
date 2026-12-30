#!/usr/bin/env python3
"""Replay the first members of archived runs and compare them bit for bit.

    python tools/replay_check.py --out output/replay --members 2 RUN [RUN ...]

Run it from the repository root, with the data record unpacked into it (or name that
directory with --ws). RUN is a repository-relative run directory of the data record,
e.g. audit/revision/runs/saudi_R3. The command recorded in the run's
run_provenance.json is executed again: the interpreter and the authors' repository
root (the recorded `cwd`) are replaced, the ensemble size is reduced, members are
saved, and the evaluation is skipped where the script allows it (the evaluation does
not change the members). The upper-tail duration mapping recorded in `arguments` is
passed explicitly, because its default changed after the runs. The members are then
compared with the archived ones: hourly domain means and wet-cell counts
(hourly.npz), the token table (tokens.parquet) or, for benchmarks without tokens, the
re-extracted events. The projects a run reads must exist (see docs/reproducing_the_paper.md,
level 4).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

def build_cmd(prov: dict, ws: Path, out: Path, n: int) -> list[str]:
    cmd = list(prov["command"])
    cmd[0] = sys.executable
    root = prov.get("cwd")
    if root:
        cmd = [c.replace(root, str(ws)) for c in cmd]
    i = cmd.index("--members")
    cmd[i + 1] = str(n)
    j = cmd.index("--out-dir")
    cmd[j + 1] = str(out)
    if "--save-members" not in cmd:
        cmd.append("--save-members")
    if cmd[1].endswith("ensemble_eval.py"):
        # the upper-tail duration default changed after the X7 runs (token_daily -> native);
        # every run records the mapping it used, so pass it explicitly
        td = prov.get("arguments", {}).get("tail_duration")
        if td and "--tail-duration" not in cmd:
            cmd += ["--tail-duration", td]
        if "--skip-metrics" not in cmd:
            cmd.append("--skip-metrics")
        if "--no-figures" not in cmd:
            cmd.append("--no-figures")
    elif "--scores" in cmd:
        cmd[cmd.index("--scores") + 1] = "core"
    return cmd


def compare(arch: Path, new: Path, n: int) -> dict:
    res = {}
    a, b = np.load(arch / "hourly.npz"), np.load(new / "hourly.npz")
    for k in ("dm", "n_wet"):
        res[k] = bool(np.array_equal(a[k][:n], b[k][:n], equal_nan=True))
    for table, key in (("tokens.parquet", "member"), ("events.parquet", "member")):
        if (arch / table).exists() and (new / table).exists():
            ta, tb = pd.read_parquet(arch / table), pd.read_parquet(new / table)
            ta = ta[ta[key] < n].reset_index(drop=True)
            tb = tb[tb[key] < n].reset_index(drop=True)
            cols = [c for c in ta.columns if c in tb.columns]
            try:
                pd.testing.assert_frame_equal(ta[cols], tb[cols], check_exact=True)
                res[table] = True
            except AssertionError:
                res[table] = False
            res[table + "_rows"] = len(ta)
            break
    res["identical"] = all(v for k, v in res.items() if isinstance(v, bool))
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ws", type=Path, default=Path("."),
                    help="repository root with the data record unpacked (default: .)")
    ap.add_argument("--out", type=Path, required=True, help="directory for the replayed runs")
    ap.add_argument("--members", type=int, default=2)
    ap.add_argument("runs", nargs="+")
    a = ap.parse_args()
    ws = a.ws.resolve()
    a.out.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
               NUMPY_MADVISE_HUGEPAGE="0")
    results = {}
    for run in a.runs:
        prov = json.loads((ws / run / "run_provenance.json").read_text())
        out = (a.out / run.replace("/", "__")).resolve()
        cmd = build_cmd(prov, ws, out, a.members)
        t0 = time.time()
        with open(a.out / (out.name + ".log"), "w") as log:
            rc = subprocess.run(cmd, cwd=ws, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
        r = {"rc": rc, "seconds": round(time.time() - t0, 1),
             "command": " ".join([Path(cmd[0]).name] + cmd[1:]).replace(str(ws) + "/", "")}
        if rc == 0:
            r.update(compare(ws / run / "members", out / "members", a.members))
        else:
            r["identical"] = False
        results[run] = r
        print(f"{'PASS' if r['identical'] else 'FAIL'}  {run}  ({r['seconds']} s)", flush=True)
    (a.out / "replay_results.json").write_text(json.dumps(results, indent=1) + "\n")
    return 0 if all(r["identical"] for r in results.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
