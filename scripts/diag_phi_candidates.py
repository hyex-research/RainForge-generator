#!/usr/bin/env python
"""How the phi rule of Sect. 2.1.6 depends on the upper end of the candidate set.

The paper chooses phi as the smallest candidate in {0.02, 0.03, 0.05, 0.10, 0.15}
whose event count is at least 75 % of the maximum over the candidates. Where the
count is still rising at 0.15 (the Amazon), the maximum, and so the choice, depends
on where the candidate set stops. This diagnostic recomputes the two curves of
Sect. 2.1.6 (event count and wet-fraction floor, observed record only, the same
code as scripts/cv_blocked.py) over an extended set and reports the rule's choice
for each upper end, on the three paper domains and on the nested 6- and 9-degree
domains of experiment A (scripts/expA_domain_size.py).

Output: projects/expA/phi_candidates.json and a table on stdout.

    python scripts/diag_phi_candidates.py                 # all nine cubes
    python scripts/diag_phi_candidates.py --cubes amazon  # a subset
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import xarray as xr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from cv_blocked import _floor_and_count  # noqa: E402

PHIS = [0.02, 0.03, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40]
UPPER = [0.15, 0.20, 0.25, 0.30, 0.40]          # upper ends of the candidate set to test
TAU, MAX_GAP, TOLERANCE = 0.1, 12, 0.75
CUBES = [f"{r}{s}" for r in ("saudi", "europe", "amazon") for s in ("", "6", "9")]


def choose(rows, upper):
    sub = [r for r in rows if r["phi"] <= upper + 1e-9]
    mx = max(r["n_events"] for r in sub)
    return min(r["phi"] for r in sub if r["n_events"] >= TOLERANCE * mx), mx


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cubes", nargs="*", default=CUBES, choices=CUBES)
    a = ap.parse_args()
    out_path = ROOT / "projects/expA/phi_candidates.json"
    out = json.loads(out_path.read_text()) if out_path.exists() else {}
    out.update({"phis": PHIS, "upper_ends": UPPER, "tolerance": TOLERANCE, "tau": TAU, "max_gap": MAX_GAP})
    res = out.setdefault("cubes", {})
    for stem in a.cubes:
        v = xr.open_dataset(ROOT / f"data/processed/{stem}_hourly.nc")["precipitation"].values
        n_cells = v.shape[1] * v.shape[2]
        n_wet = np.nan_to_num((v > TAU).sum(axis=(1, 2))).astype(np.int64)
        del v
        rows = _floor_and_count(n_wet, n_cells, PHIS, MAX_GAP)
        chosen = {str(u): dict(zip(("phi", "count_max"), choose(rows, u))) for u in UPPER}
        res[stem] = {"n_cells": int(n_cells), "rows": rows, "chosen": chosen}
        print(f"{stem:9s} " + "  ".join(f"<= {u}: {c['phi']}" for u, c in chosen.items())
              + "   | " + "  ".join(f"{r['phi']}:{r['n_events']}({r['floor_pct']:+.1f}%)" for r in rows),
              flush=True)
        out_path.write_text(json.dumps(out, indent=1))
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
