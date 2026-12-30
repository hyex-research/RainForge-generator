#!/usr/bin/env python
"""X7 tables and numbers ledger: the v5 source-data tables rebuilt from the X7 runs, and the
difference to v5 for every number.

Same metric definitions as paper/v5/audit/generate_tables.py (cv_blocked._core for the core
metrics). Sources:
  Full (R3), No type transitions (R4): audit/revision/runs/<region>_R3, _R4 (official, reused)
  Markov, NSRP: projects/<adopted>/evaluation/baseline_{markov,nsrp}_n100 (reused)
  everything else: audit/revision/runs_x7/<region>_<run>
  IDF: audit/revision/results_x7/idf_summary.csv (x7_idf.py)
Writes audit/revision/results_x7/source_data/*.csv (v5 column layout, plus extra tables) and
audit/revision/results_x7/numbers_ledger.csv (v5 value, X7 value, change, per number).
"""
from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))
from cv_blocked import _core  # noqa: E402

RUNS = ROOT / "audit/revision/runs_x7"
OFFICIAL = ROOT / "audit/revision/runs"
OUT = ROOT / "audit/revision/results_x7"
DATA = OUT / "source_data"
V5 = ROOT / "paper/v5/source_data"
REGIONS = {"amazon": ("Amazon", "amazon_gap12"), "saudi": ("Saudi Arabia", "saudi_v3"),
           "europe": ("Europe", "europe_v3")}
FOLDS = [(2001, 2006), (2007, 2012), (2013, 2018), (2019, 2024)]
MISSING: list[str] = []


def run_dir(region: str, run: str) -> Path:
    if run in ("R3", "R4"):
        return OFFICIAL / f"{region}_{run}"
    if run in ("markov", "nsrp"):
        return ROOT / "projects" / REGIONS[region][1] / "evaluation" / f"baseline_{run}_n100"
    return RUNS / f"{region}_{run}"


def metrics(region: str, run: str):
    p = run_dir(region, run) / "ensemble_metrics.json"
    if not p.exists():
        MISSING.append(str(p.relative_to(ROOT)))
        return None, None
    d = json.loads(p.read_text())
    assert d["n_members"] == 100, p
    return d, _core(d)


def csvout(name: str, rows: list[dict]) -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with (DATA / f"{name}.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)


ABLATION = [("Full model", "R3", "ablation_full_n100"),
            ("No seasonal cond.", "abl_nomonth", "ablation_nomonth_n100"),
            ("No attribute coupling", "abl_nocouple", "ablation_nocouple_n100"),
            ("No diurnal cond.", "abl_nosnap", "ablation_nosnap_n100"),
            ("Naive resampling", "naive", "baseline_resample_n100")]
EXTRA_BASELINES = [("No type transitions", "R4"), ("Markov", "markov"), ("NSRP", "nsrp")]
SENS = {"amazon": [("$g_{\\max}=6$\\,h", "sens_g6", "amazon_g6"), ("$g_{\\max}=24$\\,h", "sens_g24", "amazon_g24"),
                   ("$k=5$", "sens_k5", "amazon_k5"), ("$k=12$", "sens_k12", "amazon_k12"),
                   ("$\\phi=0.05$", "sens_phi005", "amazon_v3"), ("$\\phi=0.15$", "sens_phi015", "amazon_v2")],
        "saudi": [("$g_{\\max}=6$\\,h", "sens_g6", "saudi_g6"), ("$g_{\\max}=24$\\,h", "sens_g24", "saudi_g24"),
                  ("$k=5$", "sens_k5", "saudi_k5"), ("$k=12$", "sens_k12", "saudi_k12"),
                  ("$\\phi=0.05$", "sens_phi005", "saudi_v2"), ("$\\phi=0.10$", "sens_phi010", "saudi_gap12")],
        "europe": [("$g_{\\max}=6$\\,h", "sens_g6", "europe_g6"), ("$g_{\\max}=24$\\,h", "sens_g24", "europe_g24"),
                   ("$k=5$", "sens_k5", "europe_k5"), ("$k=12$", "sens_k12", "europe_k12"),
                   ("$\\phi=0.05$", "sens_phi005", "europe_v2"), ("$\\phi=0.10$", "sens_phi010", "europe_gap12")]}
# X7 tail-sensitivity variant -> v5 run (tailsens_*_n100) and label (make_tail_tables.VARIANTS)
TAIL_VARIANTS = [("tailmode_tail", "tail_tail_n100", "Adopted rule"),
                 ("tsens_independent", "tailsens_independent_n100", "Independent draws"),
                 ("tsens_noshift", "tailsens_noshift_n100", "No transposition"),
                 ("tsens_climoff", "tailsens_climoff_n100", "No climatology multiplier"),
                 ("tsens_novariants", "tailsens_novariants_n100", "No variants"),
                 ("x8_hourly", "tailsens_hourly_n100", "Hourly resampling"),
                 ("tsens_nomag", "tailsens_alpha2nomag_n100", "No magnitude term"),
                 ("tsens_alpha15nomag", "tailsens_alpha15_n100", "Bound $3/2$, no magnitude term")]
X8 = [("tailmode_tail", "Day mapping, geometry on (adopted rule)"),
      ("x8_hourly", "Hourly mapping, geometry on"),
      ("x8_geomoff_day", "Day mapping, geometry off"),
      ("x8_geomoff_hourly", "Hourly mapping, geometry off")]


def tail_block(d: dict) -> dict:
    inst = d.get("instantiation", {})
    a = (inst.get("sources") or {}).get("large") or {}
    sh = (inst.get("shift") or {}).get("tail") or {}
    dm = d["extremes"]["duration_maxima"]
    tail = inst.get("tail") or {}
    sc = d["scores"]

    def s(k):
        v = sc.get(k)
        return None if v is None else (v.get("mean") if isinstance(v, dict) else v)
    return dict(n_distinct=a.get("n_distinct_selected"), n_effective=a.get("n_eff_selected"),
                self_match_pct=None if a.get("self_match_frac") is None else 100 * a["self_match_frac"],
                moved_pct=100 * sh.get("frac_moved", 0), shift_km=(sh.get("shift_km") or {}).get("median"),
                alpha_clipped_pct=None if tail.get("alpha_frac_clipped") is None else 100 * tail["alpha_frac_clipped"],
                areal_ratio=float(dm["sim_band"]["mean"][-1] / dm["obs_year_band"]["mean"][-1]),
                variogram_rmse=s("variogram_rmse"), centroid_displacement_ks=s("centroid_displacement_ks"),
                diurnal_occurrence_rmse=s("diurnal_occurrence_rmse"))


def build() -> dict[str, list[dict]]:
    T: dict[str, list[dict]] = {}
    rows = []
    for key, (region, project) in REGIONS.items():
        for variant, run, v5run in ABLATION:
            _, m = metrics(key, run)
            if m:
                rows.append(dict(region=region, variant=variant, project=project,
                                 run=str(run_dir(key, run).relative_to(ROOT)), v5_run=v5run, **m))
    T["ablation"] = rows
    rows = []
    for key, (region, project) in REGIONS.items():
        for variant, run in [("Full model", "R3")] + EXTRA_BASELINES + [("Naive resampling", "naive")]:
            _, m = metrics(key, run)
            if m:
                rows.append(dict(region=region, variant=variant, run=str(run_dir(key, run).relative_to(ROOT)), **m))
    T["baselines"] = rows
    rows = []
    for key, (region, project) in REGIONS.items():
        for variant, run, proj in [("Adopted", "R3", project)] + SENS[key]:
            _, m = metrics(key, run)
            if m:
                n = json.loads((ROOT / "projects" / proj / "project.json").read_text())["n_events"]
                rows.append(dict(region=region, variant=variant, project=proj, n_events=n, **m))
    T["parameter_sensitivity"] = rows
    for scheme, tag in (("Full", "full"), ("No type transitions", "notrans"), ("Naive", "naive")):
        rows = []
        for key, (region, _) in REGIONS.items():
            for i in range(4):
                d, m = metrics(key, f"cv{i + 1}_{tag}")
                if not m:
                    continue
                n_train = json.loads((ROOT / f"projects/{key}_cv{i + 1}/project.json").read_text())["n_events"]
                rows.append(dict(region=region, fold=f"fold{i + 1}", scheme=scheme, **m,
                                 n_train_events=int(n_train),
                                 n_test_events=(d.get("independent_reference") or {}).get("n_obs_events")))
        T["cross_validation" if tag == "full" else f"cross_validation_{tag}"] = rows
    idf_p = OUT / "idf_summary.csv"
    idf = pd.read_csv(idf_p).set_index(["region", "run"]) if idf_p.exists() else None
    rows = []
    for key, (region, project) in REGIONS.items():
        phis = json.loads((ROOT / f"projects/expA/{key}/phi.json").read_text())["domains"]
        for side, run in ((3, "R3"), (6, "dom6"), (9, "dom9")):
            info = phis[f"{side}deg"]
            _, m = metrics(key, run)
            if not m:
                continue
            p = next(x for x in info["rows"] if x["phi"] == info["phi"])
            cov = err = None
            if idf is not None and (key, run) in idf.index:
                cov = 100 * idf.loc[(key, run), "in_band_frac_24yr"]
                err = idf.loc[(key, run), "median_abs_err_pct_24yr"]
            rows.append(dict(region=region, side_deg=side, phi=info["phi"], n_events=p["n_events"],
                             excluded_wet_cell_hours_pct=-p["floor_pct"], idf_coverage=cov, idf_error=err, **m))
    T["domain_extent"] = rows
    rows = []
    for key, (region, _) in REGIONS.items():
        for mode, run in (("baseline", "R3"), ("tail", "tailmode_tail"), ("all", "tailmode_all")):
            d, m = metrics(key, run)
            if d:
                tb = tail_block(d)
                tb.pop("alpha_clipped_pct")
                rows.append(dict(region=region, mode=mode, **tb,
                                 wet_fraction_pbias_pct=m["wet_fraction_pbias_pct"],
                                 hourly_intensity_ks=m["hourly_intensity_ks"],
                                 event_volume_ks=m["event_volume_ks"]))
    T["tail_modes"] = rows
    rows = []
    for key, (region, project) in REGIONS.items():
        for run, v5run, label in TAIL_VARIANTS:
            d, m = metrics(key, run)
            if d:
                tb = tail_block(d)
                rows.append(dict(region=region, variant=label, project=project, run=run, v5_run=v5run,
                                 shift_km=tb["shift_km"], alpha_clipped_pct=tb["alpha_clipped_pct"],
                                 variogram_rmse=tb["variogram_rmse"], **m))
    T["tail_sensitivity"] = rows
    rows = []
    for key, (region, project) in REGIONS.items():
        for run, label in X8:
            d, m = metrics(key, run)
            if d:
                r = dict(region=region, setting=label, run=run, **tail_block(d), **m)
                if idf is not None and (key, run) in idf.index:
                    r.update(idf_coverage=100 * idf.loc[(key, run), "in_band_frac_24yr"],
                             idf_median_abs_err=idf.loc[(key, run), "median_abs_err_pct_24yr"],
                             idf_median_signed_err=idf.loc[(key, run), "median_signed_err_pct_24yr"])
                rows.append(r)
    T["x8"] = rows
    return T


# ── numbers ledger: v5 source_data vs X7 ─────────────────────────────────────
KEYS = {"ablation": ["region", "variant"], "parameter_sensitivity": ["region", "variant"],
        "cross_validation": ["region", "fold"], "domain_extent": ["region", "side_deg"],
        "tail_modes": ["region", "mode"], "tail_sensitivity": ["region", "variant"]}


def ledger(T: dict) -> pd.DataFrame:
    out = []
    for name, keys in KEYS.items():
        v5p = V5 / f"{name}.csv"
        if not v5p.exists() or not T.get(name):
            continue
        a = pd.read_csv(v5p)
        b = pd.DataFrame(T[name])
        for _, rb in b.iterrows():
            sel = np.ones(len(a), bool)
            for k in keys:
                sel &= (a[k].astype(str) == str(rb[k])).to_numpy()
            if not sel.any():
                continue
            ra = a[sel].iloc[0]
            for col in a.columns:
                if col in keys or col in ("project", "run", "v5_run") or col not in b.columns:
                    continue
                va, vb = ra[col], rb[col]
                row = dict(table=name, **{k: rb[k] for k in keys}, metric=col, v5=va, x7=vb)
                try:
                    fa, fb = float(va), float(vb)
                    row["change"] = fb - fa
                    row["rel_change_pct"] = 100 * (fb - fa) / abs(fa) if fa not in (0.0,) and math.isfinite(fa) else None
                except (TypeError, ValueError):
                    row["change"] = None if str(va) == str(vb) else "changed"
                out.append(row)
    return pd.DataFrame(out)


def main():
    T = build()
    for name, rows in T.items():
        if rows:
            csvout(name, rows)
    L = ledger(T)
    OUT.mkdir(parents=True, exist_ok=True)
    L.to_csv(OUT / "numbers_ledger.csv", index=False)
    print({k: len(v) for k, v in T.items()})
    print(f"ledger rows: {len(L)}; missing runs: {len(MISSING)}")
    for m in MISSING[:200]:
        print("  missing", m)


if __name__ == "__main__":
    main()
