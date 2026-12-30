#!/usr/bin/env python
"""Blocked temporal cross-validation of RainForge (revision round 4, item A1).

The paper's evaluation is in-sample: the same 24-year record supplies the event
library, the fitted distributions and the reference climatology. This script
holds out one contiguous 6-year block at a time (four folds), rebuilds the
project from the remaining 18 years (event library, typing, all distributions;
the held-out hours are set to missing so no event can span the hole), generates
a 100-member ensemble from that training-only model and evaluates it against the
held-out block alone. The gap between the last training event before the hole and
the first after it is excluded from the fitted gap distributions
(``--max-fit-gap``, 8760 h; the longest natural gap in any region is 3480 h).

This is an out-of-sample test of climatological reproduction, not a forecast:
a stochastic generator is not expected to match the held-out years hour by hour,
and folds 2 and 3 train on years after the test block.

Sub-commands
------------
    build-run   build the 12 fold projects and run the fold ensembles
    summarize   collect fold metrics into projects/cv_summary.json (+ markdown)
    phi-check   floor and event-count curves against phi from the 18 training
                years alone, per fold (does the threshold choice depend on the
                held-out years?)

    python scripts/cv_blocked.py build-run --members 100
    python scripts/cv_blocked.py summarize
    python scripts/cv_blocked.py phi-check
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
PY = sys.executable
PROC = ROOT / "data" / "processed"

REGIONS = {"amazon": dict(phi=0.10, adopted="amazon_gap12"),
           "saudi": dict(phi=0.02, adopted="saudi_v3"),
           "europe": dict(phi=0.02, adopted="europe_v3")}
FOLDS = [(2001, 2006), (2007, 2012), (2013, 2018), (2019, 2024)]
MAX_GAP, K, TAU = 12, 8, 0.1
MAX_FIT_GAP = 8760.0          # 1 year: excludes only the gaps that straddle the hole


def _pid(region: str, fold: int) -> str:
    return f"{region}_cv{fold + 1}"


def _env() -> dict:
    # One thread per process: the evaluation is embarrassingly parallel across
    # folds and dask/zarr otherwise open ~48 threads each.
    env = dict(os.environ)
    env.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
               BLOSC_NTHREADS="1", DASK_SCHEDULER="synchronous",
               DASK_NUM_WORKERS="1")
    return env


# ── build-run ────────────────────────────────────────────────────────────────

def _fold_commands(region: str, fold: int, members: int, out_name: str) -> list[list[str]]:
    y1, y2 = FOLDS[fold]
    pid = _pid(region, fold)
    cmds = []
    if not (ROOT / "projects" / pid).exists():
        cmds.append([PY, "scripts/bootstrap_project.py",
                     "--raw", str(PROC / f"{region}_hourly.nc"),
                     "--var", "precipitation", "--time", "time", "--y", "lat", "--x", "lon",
                     "--unit", "mm/h", "--threshold", str(TAU), "--min-duration", "1",
                     "--min-volume", "0.0", "--wet-fraction", str(REGIONS[region]["phi"]),
                     "--max-gap", str(MAX_GAP), "--n-clusters", str(K),
                     "--mask-years", f"{y1}-{y2}", "--project-id", pid])
    cmds.append([PY, "scripts/ensemble_eval.py", "--project", f"projects/{pid}",
                 "--members", str(members), "--condition-on", "month", "--couple", "--snap",
                 "--obs", str(PROC / f"{region}_hourly.nc"), "--obs-years", f"{y1}-{y2}",
                 "--max-fit-gap", str(MAX_FIT_GAP), "--out-name", out_name, "--no-figures"])
    return cmds


def cmd_build_run(args) -> None:
    (ROOT / "logs").mkdir(exist_ok=True)
    procs = []
    for region in args.regions:
        for fold in range(len(FOLDS)):
            if args.folds and (fold + 1) not in args.folds:
                continue
            pid = _pid(region, fold)
            cmds = _fold_commands(region, fold, args.members, args.out_name)
            log = open(ROOT / "logs" / f"cv_{pid}.log", "w")
            # chain the fold's commands in one shell so build precedes evaluation
            shell = " && ".join(" ".join(c) for c in cmds)
            procs.append((pid, subprocess.Popen(shell, shell=True, cwd=ROOT, env=_env(),
                                                stdout=log, stderr=subprocess.STDOUT)))
            print(f"[launch] {pid}  ({len(cmds)} step{'s' if len(cmds) > 1 else ''})")
    if args.wait:
        for pid, p in procs:
            rc = p.wait()
            print(f"[done] {pid} rc={rc}")


# ── summarize ────────────────────────────────────────────────────────────────

def _inband(obs, band) -> float:
    """Fraction of obs values inside [lo, hi] of the synthetic band."""
    o = np.atleast_1d(np.asarray(obs, float))
    lo = np.atleast_1d(np.asarray(band["lo"], float))
    hi = np.atleast_1d(np.asarray(band["hi"], float))
    return float(np.mean((o >= lo) & (o <= hi)))


def _rmse(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.sqrt(np.mean((a - b) ** 2)))


def _core(r: dict) -> dict:
    """The memo's four metric groups, from one ensemble_metrics.json."""
    d, s, e, x = r["distribution"], r["scores"], r["event"], r["extremes"]
    wf = d["wet_fraction"]
    mc = d["monthly_climatology"]
    di = d["diurnal_occurrence"]
    ec = e["event_count"]
    iq = x["intensity_quantiles"]
    dm = x["duration_maxima"]
    i24 = dm["durations"].index(24)
    acf_i = d["acf_intensity"]
    # daily-lag (24 h) intensity autocorrelation, obs and synthetic mean
    l24 = acf_i["lags"].index(24) if 24 in acf_i["lags"] else -1
    return {
        # occurrence
        "wet_fraction_pbias_pct": s["wet_fraction_pbias_pct"]["mean"],
        "wet_fraction_obs_in_band": bool(wf["sim_band"]["lo"] <= wf["obs"] <= wf["sim_band"]["hi"]),
        "monthly_months_in_band": int(round(12 * _inband(mc["obs"], mc["sim_band"]))),
        "monthly_rmse_rel": _rmse(mc["obs"], mc["sim_band"]["mean"]) / float(np.mean(mc["obs"])),
        # diurnal
        "diurnal_rmse": s["diurnal_occurrence_rmse"]["mean"],
        "diurnal_hours_in_band": int(round(24 * _inband(di["obs"], di["sim_band"]))),
        # persistence
        "dry_spell_ks": s["dry_spell_ks"]["mean"],
        "wet_spell_ks": s["wet_spell_ks"]["mean"],
        "acf_intensity_rmse": s["acf_intensity_rmse"]["mean"],
        "acf24_obs": acf_i["obs"][l24], "acf24_sim": acf_i["sim_band"]["mean"][l24],
        "event_count_obs_per_yr": ec["obs_per_year_band"]["mean"],
        "event_count_sim_per_yr": ec["sim_band"]["mean"],
        "event_duration_ks": s["event_duration_ks"]["mean"],
        "event_volume_ks": s["event_volume_ks"]["mean"],
        # common extremes (single-year, like for like)
        "intensity_q_in_band": _inband(iq["obs"], iq["sim_band"]),
        "intensity_q999_ratio": iq["sim_band"]["mean"][-1] / iq["obs"][-1],
        "areal_max24_ratio": dm["sim_band"]["mean"][i24] / dm["obs_year_band"]["mean"][i24],
        "areal_max_in_band": _inband(dm["obs_year_band"]["mean"], dm["sim_band"]),
        "hourly_intensity_ks": s["hourly_intensity_ks"]["mean"],
    }


def cmd_summarize(args) -> None:
    out = {"folds": [list(f) for f in FOLDS], "max_fit_gap_hours": MAX_FIT_GAP, "regions": {}}
    lines = ["# Blocked cross-validation summary", "",
             f"Folds: {FOLDS}; in-sample reference = adopted project, ensemble_n100.", ""]
    for region, spec in REGIONS.items():
        ref_p = ROOT / "projects" / spec["adopted"] / "evaluation" / "ensemble_n100" / "ensemble_metrics.json"
        ref = _core(json.loads(ref_p.read_text())) if ref_p.exists() else None
        folds = {}
        for fold in range(len(FOLDS)):
            p = ROOT / "projects" / _pid(region, fold) / "evaluation" / args.out_name / "ensemble_metrics.json"
            if not p.exists():
                continue
            r = json.loads(p.read_text())
            c = _core(r)
            c["n_train_events"] = int(json.loads(
                (ROOT / "projects" / _pid(region, fold) / "project.json").read_text())["n_events"])
            c["n_test_events"] = r.get("independent_reference", {}).get("n_obs_events")
            folds[f"fold{fold + 1}"] = c
        out["regions"][region] = {"in_sample": ref, "folds": folds}
        if not folds:
            continue
        keys = list(next(iter(folds.values())).keys())
        lines += [f"## {region}", "", "| metric | in-sample | " +
                  " | ".join(folds.keys()) + " | fold mean |", "|---|---|" + "---|" * (len(folds) + 1)]
        for k in keys:
            vals = [folds[f][k] for f in folds]
            num = all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in vals)
            fm = f"{np.mean(vals):.3g}" if num else ""
            refv = "" if ref is None or k not in ref else (f"{ref[k]:.3g}" if isinstance(ref[k], float) else str(ref[k]))
            lines.append(f"| {k} | {refv} | " + " | ".join(
                f"{v:.3g}" if isinstance(v, float) else str(v) for v in vals) + f" | {fm} |")
        lines.append("")
    (ROOT / "projects" / "cv_summary.json").write_text(json.dumps(out, indent=2) + "\n")
    (ROOT / "projects" / "cv_summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"[saved] projects/cv_summary.json, projects/cv_summary.md")


# ── phi-check ────────────────────────────────────────────────────────────────

def _floor_and_count(n_wet_t: np.ndarray, n_cells: int, phis, max_gap: int):
    """Structural wet-fraction floor (%) and event count for each phi.

    ``n_wet_t`` is the number of wet cells per hour (missing hours = 0). The floor
    is the relative loss of wet cell-hours when only hours inside events count
    (Supplement Sect. S3): hours whose wet area is <= phi belong to no event.
    """
    from rainforge_core.events.extraction import _segment_wet_runs
    total = float(n_wet_t.sum())
    frac = n_wet_t / n_cells
    res = []
    for phi in phis:
        wet = (frac > phi).tolist()
        runs = _segment_wet_runs(wet, max_gap)
        inside = sum(float(n_wet_t[a:b + 1].sum()) for a, b in runs)
        res.append({"phi": phi, "n_events": len(runs),
                    "floor_pct": 100.0 * (inside - total) / total})
    return res


def cmd_phi_check(args) -> None:
    import xarray as xr
    phis = [0.02, 0.03, 0.05, 0.10, 0.15]
    out = {"phis": phis, "regions": {}}
    for region in args.regions:
        da = xr.open_dataset(PROC / f"{region}_hourly.nc")["precipitation"]
        years = da["time"].dt.year.values
        vals = da.values
        n_cells = vals.shape[1] * vals.shape[2]
        n_wet_full = (vals > TAU).sum(axis=(1, 2)).astype(np.int64)
        del vals
        rows = {"full": _floor_and_count(n_wet_full, n_cells, phis, MAX_GAP)}
        for fold, (y1, y2) in enumerate(FOLDS):
            n_wet = n_wet_full.copy()
            n_wet[(years >= y1) & (years <= y2)] = 0          # held-out hours = missing = dry
            rows[f"fold{fold + 1}"] = _floor_and_count(n_wet, n_cells, phis, MAX_GAP)
        out["regions"][region] = rows
        print(f"\n== {region}  (floor % / event count)")
        print("phi     " + "".join(f"{k:>18}" for k in rows))
        for i, phi in enumerate(phis):
            print(f"{phi:<8}" + "".join(
                f"{rows[k][i]['floor_pct']:>8.1f} /{rows[k][i]['n_events']:>7d}" for k in rows))
    (ROOT / "projects" / "cv_phi_check.json").write_text(json.dumps(out, indent=2) + "\n")
    print("\n[saved] projects/cv_phi_check.json")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build-run")
    b.add_argument("--regions", nargs="+", default=list(REGIONS), choices=list(REGIONS))
    b.add_argument("--folds", nargs="*", type=int, default=None, help="1-based fold numbers")
    b.add_argument("--members", type=int, default=100)
    b.add_argument("--out-name", default="cv_n100")
    b.add_argument("--wait", action="store_true")
    s = sub.add_parser("summarize")
    s.add_argument("--out-name", default="cv_n100")
    p = sub.add_parser("phi-check")
    p.add_argument("--regions", nargs="+", default=list(REGIONS), choices=list(REGIONS))
    args = ap.parse_args()
    {"build-run": cmd_build_run, "summarize": cmd_summarize, "phi-check": cmd_phi_check}[args.cmd](args)


if __name__ == "__main__":
    main()
