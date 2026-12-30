#!/usr/bin/env python
"""Compare the first three quick-start members with the published run.

The quick start rebuilds the Saudi Arabia project of the paper from the same
hourly input and generates members with the v1.0 defaults and the same seeds, so
members 0-2 must equal members 0-2 of the paper's 100-member run (R3): the hourly
domain-mean precipitation, the hourly number of wet cells, and the generated event
sequence (tokens with their source events and transforms).

Bitwise identity is expected with the package versions of environment-lock.yml.
Other versions of numpy, scipy, pandas or scikit-learn can change the last bits of
some floating-point results; the script then reports the largest difference.

    python examples/quickstart/check_quickstart.py output/quickstart/ensemble/members
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent / "expected"


def main(members_dir: str) -> int:
    d = Path(members_dir)
    exp = np.load(HERE / "saudi_R3_members_0-2.npz")
    got = np.load(d / "hourly.npz")
    if got["dm"].shape[0] < 3:
        print("FAIL: the run has fewer than three members (set MEMBERS>=3)")
        return 1
    ok = True
    for key, what in [("dm", "hourly domain-mean precipitation"),
                      ("n_wet", "hourly number of wet cells")]:
        a, b = exp[key], got[key][:3]
        same = a.shape == b.shape and np.array_equal(a, b, equal_nan=True)
        if same:
            print(f"PASS  {what}: members 0-2 identical to the published run")
        else:
            ok = False
            diff = np.nanmax(np.abs(a.astype(float) - b.astype(float))) if a.shape == b.shape else "shape"
            print(f"FAIL  {what}: differs from the published run (max |diff| = {diff})")
    te = pd.read_parquet(HERE / "saudi_R3_tokens_0-2.parquet")
    tg = pd.read_parquet(d / "tokens.parquet")
    tg = tg[tg["member"] < 3].reset_index(drop=True)
    cols = [c for c in te.columns if c in tg.columns]
    try:
        pd.testing.assert_frame_equal(te[cols], tg[cols], check_exact=True)
        print(f"PASS  event sequence: {len(te)} tokens of members 0-2 identical "
              f"({len(cols)} columns)")
    except AssertionError as e:
        ok = False
        print(f"FAIL  event sequence differs: {str(e).splitlines()[0]}")
    print("Quick start reproduces the published run." if ok else
          "Differences found; see the note on package versions in this script.")
    return 0 if ok else 1


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    sys.exit(main(sys.argv[1]))
