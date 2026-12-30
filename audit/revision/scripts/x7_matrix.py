#!/usr/bin/env python
"""X7 run matrix (round 5, plan C + climoff): 105 ensemble runs and 9 ARF / correlation jobs.

Every ensemble run uses the frozen R3 defaults, the 24-year fit, 100 members (seeds 0-99), the
2020 calendar and --save-members; only the flags listed below differ from the default run.
Reused, not rerun: Full (R3) and No-transition (R4) in audit/revision/runs/<region>_R3, _R4;
Markov and NSRP; R3 IDF (results_x1); X6.

Scoring scope (--scores): full for Naive, the upper-tail modes, the upper-tail sensitivity and
X8; core (no spatial-structure or continuity diagnostics) for the ablations, the parameter
sensitivity, the 6 and 9 degree domains and the four-fold CV, whose tables use core metrics only.

Outputs: audit/revision/runs_x7/<id>/ (ensemble_metrics.json, members/, run_provenance.json,
run.log, time.txt, status.json). ARF / correlation: audit/revision/runs_x7/expA/<region>/.

  python audit/revision/scripts/x7_matrix.py     # writes audit/revision/x7_matrix.csv
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
RUNS = ROOT / "audit/revision/runs_x7"
PY = sys.executable
sys.path.insert(0, str(ROOT / "scripts"))
from paper_regions import ADOPTED  # noqa: E402

REGIONS = ("amazon", "saudi", "europe")
MEMBERS, YEAR = 100, 2020
OFFICIAL = ROOT / "audit/revision/runs"            # R3, R4 (reused)

PHI_ALT = {"amazon": [("phi005", "amazon_v3"), ("phi015", "amazon_v2")],
           "saudi": [("phi005", "saudi_v2"), ("phi010", "saudi_gap12")],
           "europe": [("phi005", "europe_v2"), ("phi010", "europe_gap12")]}
FOLDS = [(2001, 2006), (2007, 2012), (2013, 2018), (2019, 2024)]
MAX_FIT_GAP = "8760"                               # as scripts/cv_blocked.py

ABLATION = {"nomonth": ["--condition-on", "none"],
            "nocouple": ["--no-couple"],
            "nosnap": ["--no-snap"]}
# X7 ran (cbeea42) with token_daily as the --tail-duration default. The default is native since
# 2026-12-20, so the day mapping is now stated explicitly; the commands are otherwise unchanged and
# reproduce the X7 runs (their run_provenance.json records tail_duration = token_daily).
DAILY = ["--tail-duration", "token_daily"]
TAIL = ["--tail-rule", "--transpose", "tail"] + DAILY  # the upper-tail rule (scripts/exp_tail_diversity.py)
TAIL_MODES = {"tail": TAIL, "all": ["--tail-rule", "--transpose", "all"] + DAILY}
TAIL_SENS = {                                      # one setting changed against TAIL
    "noshift": ["--transpose", "off"],
    "novariants": ["--augment", "off"],
    "nomag": ["--tail-magnitude-weight", "0"],
    "alpha15nomag": ["--tail-alpha-max", "1.5", "--tail-magnitude-weight", "0"],
    "independent": ["--tail-draw", "independent"],
    "climoff": ["--shift-climatology", "off"],
}
X8 = {"hourly": ["--tail-rule", "--transpose", "tail", "--tail-duration", "token"],
      "geomoff_day": ["--tail-rule", "--transpose", "off", "--augment", "off"] + DAILY,
      "geomoff_hourly": ["--tail-rule", "--transpose", "off", "--augment", "off",
                         "--tail-duration", "token"]}

# Per-run estimates for scheduling and the remaining-budget projection: 100-member wall hours at
# low load (x7_budget.py: t100) and peak RSS in GB (x7_budget.py, rounded up).
T100 = {  # class -> region -> h
    "full3": {"amazon": 0.533, "europe": 0.459, "saudi": 0.375},
    "tail3": {"amazon": 0.554, "europe": 0.478, "saudi": 0.391},
    "core3": {"amazon": 0.208, "europe": 0.143, "saudi": 0.046},
    "cv": {"amazon": 0.105, "europe": 0.073, "saudi": 0.033},
    "core6": {"amazon": 0.620, "europe": 0.428, "saudi": 0.138},
    "core9": {"amazon": 1.318, "europe": 0.910, "saudi": 0.290},
    "arf3": {"amazon": 0.15, "europe": 0.15, "saudi": 0.15},
    "arf6": {"amazon": 0.4, "europe": 0.4, "saudi": 0.4},
    "arf9": {"amazon": 0.8, "europe": 0.8, "saudi": 0.8},
}
PEAK_GB = {"full3": 9, "tail3": 10, "core3": 8, "cv": 6, "core6": 33, "core9": 72,
           "arf3": 10, "arf6": 22, "arf9": 40}
# start order: the longest domain runs first, the four-fold CV last
PRIORITY = {"domain9": 0, "domain6": 1, "tail_sens": 2, "x8": 2, "tail_mode": 2, "naive": 2,
            "ablation": 3, "sensitivity": 3, "arf": 4, "cv": 5}


def _ens(proj: str, out: Path, scope: str, flags: list[str]) -> list[str]:
    return [PY, "scripts/ensemble_eval.py", "--project", f"projects/{proj}",
            "--members", str(MEMBERS), "--year", str(YEAR), "--no-figures", "--save-members",
            "--scores", scope, "--out-dir", str(out), *flags]


def _naive(proj: str, out: Path, scope: str, flags: list[str]) -> list[str]:
    return [PY, "scripts/baselines.py", "--project", f"projects/{proj}", "--method", "resample",
            "--members", str(MEMBERS), "--year", str(YEAR), "--save-members",
            "--scores", scope, "--out-dir", str(out), *flags]


def _job(jid, group, region, cls, scope, cmd, kind="ensemble", after=(), extra=None):
    return {"id": jid, "group": group, "region": region, "class": cls, "scope": scope,
            "kind": kind, "cmd": cmd, "after": list(after), "dir": str(RUNS / jid),
            "est_h": T100[cls][region], "est_gb": PEAK_GB[cls],
            "priority": PRIORITY[group], "nine_deg": cls in ("core9", "arf9"), **(extra or {})}


def build() -> list[dict]:
    jobs = []
    for r in REGIONS:
        p = ADOPTED[r]
        out = lambda jid: RUNS / jid  # noqa: E731
        jid = f"{r}_naive"
        jobs.append(_job(jid, "naive", r, "full3", "full", _naive(p, out(jid), "full", []),
                         kind="naive"))
        for k, fl in ABLATION.items():
            jid = f"{r}_abl_{k}"
            jobs.append(_job(jid, "ablation", r, "core3", "core", _ens(p, out(jid), "core", fl)))
        sens = [(f"g6", f"{r}_g6"), ("g24", f"{r}_g24"), ("k5", f"{r}_k5"), ("k12", f"{r}_k12"),
                *PHI_ALT[r]]
        for k, proj in sens:
            jid = f"{r}_sens_{k}"
            jobs.append(_job(jid, "sensitivity", r, "core3", "core", _ens(proj, out(jid), "core", [])))
        for side in (6, 9):
            jid = f"{r}_dom{side}"
            jobs.append(_job(jid, f"domain{side}", r, f"core{side}", "core",
                             _ens(f"expA_{r}{side}", out(jid), "core", [])))
        for k, fl in TAIL_MODES.items():
            jid = f"{r}_tailmode_{k}"
            jobs.append(_job(jid, "tail_mode", r, "tail3", "full", _ens(p, out(jid), "full", fl)))
        for k, fl in TAIL_SENS.items():
            jid = f"{r}_tsens_{k}"
            jobs.append(_job(jid, "tail_sens", r, "tail3", "full",
                             _ens(p, out(jid), "full", TAIL + fl)))
        for k, fl in X8.items():
            jid = f"{r}_x8_{k}"
            jobs.append(_job(jid, "x8", r, "tail3", "full", _ens(p, out(jid), "full", fl)))
        obs = f"data/processed/{r}_hourly.nc"
        for i, (y1, y2) in enumerate(FOLDS, start=1):
            cvp = f"{r}_cv{i}"
            ref = ["--obs", obs, "--obs-years", f"{y1}-{y2}", "--max-fit-gap", MAX_FIT_GAP]
            jid = f"{r}_cv{i}_full"
            jobs.append(_job(jid, "cv", r, "cv", "core", _ens(cvp, out(jid), "core", ref)))
            jid = f"{r}_cv{i}_notrans"
            jobs.append(_job(jid, "cv", r, "cv", "core",
                             _ens(cvp, out(jid), "core", ref + ["--type-sampling", "month_marginal"])))
            jid = f"{r}_cv{i}_naive"
            jobs.append(_job(jid, "cv", r, "cv", "core", _naive(cvp, out(jid), "core", ref),
                             kind="naive"))
    # ARF and correlation-distance (scripts/expA_domain_size.py metrics): regenerate the members
    # of the domain runs (the 3-degree one is the official R3) and require them to be identical.
    for r in REGIONS:
        arf_out = RUNS / "expA" / r
        for side in (3, 6, 9):
            ref = OFFICIAL / f"{r}_R3" if side == 3 else RUNS / f"{r}_dom{side}"
            cmd = [PY, "scripts/expA_domain_size.py", "metrics", "--region", r,
                   "--members", str(MEMBERS), "--domains", f"{side}deg", "--out", str(arf_out),
                   "--check-members", f"{side}deg={ref}"]
            jobs.append(_job(f"{r}_arf{side}", "arf", r, f"arf{side}", "-", cmd, kind="arf",
                             after=[] if side == 3 else [f"{r}_dom{side}"],
                             extra={"metrics_file": str(arf_out / f"metrics_{side}deg.json")}))
    ids = [j["id"] for j in jobs]
    assert len(ids) == len(set(ids))
    return jobs


def main():
    jobs = build()
    n_ens = sum(j["kind"] != "arf" for j in jobs)
    out = ROOT / "audit/revision/x7_matrix.csv"
    with out.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "group", "region", "scope", "class", "est_h_low_load", "est_peak_gb",
                    "after", "command"])
        for j in jobs:
            w.writerow([j["id"], j["group"], j["region"], j["scope"], j["class"], j["est_h"],
                        j["est_gb"], " ".join(j["after"]),
                        " ".join(c.replace(str(ROOT) + "/", "") for c in j["cmd"][1:])])
    by = {}
    for j in jobs:
        by[j["group"]] = by.get(j["group"], 0) + 1
    print(f"{n_ens} ensemble runs + {len(jobs) - n_ens} ARF jobs -> {out.relative_to(ROOT)}")
    print("  " + ", ".join(f"{g} {n}" for g, n in by.items()))


if __name__ == "__main__":
    main()
