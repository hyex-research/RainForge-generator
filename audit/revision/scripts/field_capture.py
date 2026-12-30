"""Capture the generated precipitation fields of scripts/ensemble_eval.py.

Runs ``ensemble_eval.main`` of a chosen code tree unchanged (``--root``) and
wraps its ``_generate_member`` so that every generated member cube is seen
before it is evaluated. Nothing in the generator is reimplemented.

Modes
  fields     save the complete (member, time, y, x) float32 cubes to --out (.npz),
             for bitwise comparison between two code trees.
  quantiles  per member: check the domain-mean hourly series against a saved
             run (--check-run, members/hourly.npz 'dm', bitwise), store the
             exact wet-hour intensity quantiles (np.percentile of all cell-hours
             > 0.1 mm/h, as evaluation.fields.intensity_quantiles) and a
             histogram of the wet-hour intensities on log bins of relative
             width 1e-4 (0.1 to 2000 mm/h), so that synthetic 24-year records
             can be pooled afterwards (x7_quantiles_eq.py). Optionally keep the
             sorted wet-hour values of each member (--keep-values DIR) to check
             pooled quantiles exactly.

Usage
  python audit/revision/scripts/field_capture.py --root <tree> --mode fields \
      --out cubes.npz -- --project projects/amazon_gap12 --members 2 [ensemble_eval flags]
Everything after ``--`` is passed to ensemble_eval; --year 2020, --no-figures,
--skip-metrics and a scratch --out-dir are added.
"""
from __future__ import annotations

import argparse
import importlib
import sys
import tempfile
from pathlib import Path

import numpy as np

THRESH = 0.1
Q = (90.0, 99.0, 99.9)
LOG_STEP = np.log1p(1e-4)
N_BINS = int(np.ceil(np.log(2000.0 / THRESH) / LOG_STEP)) + 1


def hist_of(v: np.ndarray) -> np.ndarray:
    k = np.floor(np.log(v.astype(np.float64) / THRESH) / LOG_STEP).astype(np.int64)
    k = np.clip(k, 0, N_BINS - 1)
    return np.bincount(k, minlength=N_BINS).astype(np.int32)


def main() -> None:
    argv = sys.argv[1:]
    cut = argv.index("--")
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--mode", choices=["fields", "quantiles"], required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--check-run", type=Path, default=None)
    ap.add_argument("--keep-values", type=Path, default=None)
    a = ap.parse_args(argv[:cut])
    passthru = argv[cut + 1:]

    root = a.root.resolve()
    sys.path.insert(0, str(root / "scripts"))
    sys.path.insert(0, str(root / "packages/core"))
    import rainforge_core  # noqa: E402
    assert Path(rainforge_core.__file__).resolve().is_relative_to(root), rainforge_core.__file__
    E = importlib.import_module("ensemble_eval")
    assert Path(E.__file__).resolve().is_relative_to(root), E.__file__
    print(f"[root] rainforge_core from {rainforge_core.__file__}; ensemble_eval from {E.__file__}", flush=True)

    ref_dm = np.load(a.check_run / "members/hourly.npz")["dm"] if a.check_run else None
    if a.keep_values:
        a.keep_values.mkdir(parents=True, exist_ok=True)
    cubes, seeds, exact, hists, dm_ok = [], [], [], [], []
    orig = E._generate_member

    def wrapped(*args, **kw):
        cube, sim_cat = orig(*args, **kw)
        if cube is None:
            return cube, sim_cat
        m = int(kw["seed"])
        vals = cube.values
        seeds.append(m)
        if a.mode == "fields":
            cubes.append(np.array(vals, dtype=np.float32, copy=True))
        else:
            if ref_dm is not None:
                dm = vals.astype(np.float64).mean(axis=(1, 2))
                dm_ok.append(bool(np.array_equal(dm, ref_dm[m])))
            v = vals.ravel()
            v = v[np.isfinite(v)]
            v = v[v > THRESH]
            exact.append([float(np.percentile(v, q)) for q in Q])
            hists.append(hist_of(v))
            if a.keep_values:
                np.save(a.keep_values / f"member{m:03d}.npy", np.sort(v.astype(np.float32)))
        return cube, sim_cat

    E._generate_member = wrapped
    with tempfile.TemporaryDirectory() as tmp:
        sys.argv = ["ensemble_eval.py", *passthru, "--year", "2020", "--no-figures", "--skip-metrics",
                    "--out-dir", tmp]
        E.main()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    if a.mode == "fields":
        np.savez_compressed(a.out, seeds=np.array(seeds), cubes=np.stack(cubes))
    else:
        np.savez_compressed(a.out, seeds=np.array(seeds), exact_q=np.array(exact), hist=np.stack(hists),
                            quantiles=np.array(Q), dm_matches_reference=np.array(dm_ok),
                            log_step=LOG_STEP, threshold=THRESH)
        if dm_ok:
            print(f"[check] members matching {a.check_run}: {sum(dm_ok)}/{len(dm_ok)}", flush=True)
    print(f"[saved] {a.out}  members={len(seeds)}", flush=True)


if __name__ == "__main__":
    main()
