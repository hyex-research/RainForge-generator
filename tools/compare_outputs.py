#!/usr/bin/env python3
"""Compare regenerated result files with the archived ones.

    python tools/compare_outputs.py --new . --ref ../archived --out output/compare_level2.json \
        'audit/revision/results_x7/*.csv' ...

--ref is a second, untouched copy of the data record (the level-2 scripts overwrite
their outputs in place); --new is the directory where they were run again.

For every archived file matching a pattern: 'identical' (same bytes), 'equal' (CSV/JSON
content equal, formatting aside), 'close' (CSV numbers within rtol 1e-9), 'different'
or 'missing'. Figures (PDF/PNG) are not compared.
"""
from __future__ import annotations

import argparse
import filecmp
import json
from pathlib import Path

import numpy as np
import pandas as pd


def status(new: Path, ref: Path) -> tuple[str, str]:
    if not new.exists():
        return "missing", ""
    if filecmp.cmp(new, ref, shallow=False):
        return "identical", ""
    if ref.suffix == ".json":
        return ("equal", "") if json.loads(new.read_text()) == json.loads(ref.read_text()) else ("different", "json")
    if ref.suffix == ".csv":
        a, b = pd.read_csv(ref), pd.read_csv(new)
        if list(a.columns) != list(b.columns) or a.shape != b.shape:
            return "different", f"shape {a.shape} vs {b.shape}"
        if a.equals(b):
            return "equal", ""
        num = a.select_dtypes("number").columns
        other = [c for c in a.columns if c not in num]
        if not a[other].astype(str).equals(b[other].astype(str)):
            return "different", "text columns"
        x, y = a[num].to_numpy(float), b[num].to_numpy(float)
        ok = np.isclose(x, y, rtol=1e-9, atol=0, equal_nan=True)
        if ok.all():
            return "close", ""
        rel = np.nanmax(np.abs(x - y)[~ok] / np.maximum(np.abs(x[~ok]), 1e-300))
        return "different", f"{int((~ok).sum())} values, max rel diff {rel:.3g}"
    return "different", "bytes"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--new", type=Path, required=True)
    ap.add_argument("--ref", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("patterns", nargs="+")
    a = ap.parse_args()
    res = {}
    for pat in a.patterns:
        for ref in sorted(a.ref.glob(pat)):
            if ref.suffix in (".pdf", ".png", ".svg") or not ref.is_file():
                continue
            rel = str(ref.relative_to(a.ref))
            s, note = status(a.new / rel, ref)
            res[rel] = {"status": s, "note": note}
            print(f"{s:9s}  {rel}  {note}")
    a.out.write_text(json.dumps(res, indent=1) + "\n")
    bad = [k for k, v in res.items() if v["status"] in ("different", "missing")]
    print(f"{len(res) - len(bad)} of {len(res)} files reproduced")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
