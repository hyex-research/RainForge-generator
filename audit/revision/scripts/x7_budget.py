#!/usr/bin/env python
"""X7 budget: run matrix x measured per-run cost -> core-hours, wall time, peak memory.

Inputs (all measured on this machine, 2026-12-14, single-threaded pinned processes):
  * T10: wall time of a 10-member run at low load (x7_cost/verify2, verify3; 1-8 processes,
    one or two per CCD). Full scores include the pre-sorted observed sample.
  * Scaling 10 -> 100 members: x9.5 for full scores (fixed part ~6 % of a 10-member run, from the
    cProfile pilots), x9 for core scores (larger fixed share), Saudi 3-degree core measured (x6.6).
  * Load factor: per-run slowdown when 16 runs share the machine with the other user's jobs.
    Measured on the real 3-degree workload (scratch test, Amazon, 10 members): 8 processes 2.3x,
    16 processes 3.6x the single-process time. The budget uses 2.3x (low) and 3.6x (high).
  * Peak memory of a 100-member run = peak of the 10-member run + 90 x member cube (float32).
Output: audit/revision/x7_cost/x7_budget.csv and a printed summary.
"""
from __future__ import annotations

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "audit/revision/x7_cost/x7_budget.csv"

# 10-member low-load wall time (s) and peak RSS (GB); A = Amazon, E = Europe, S = Saudi
T10 = {  # measured unless marked est.
    ("full3", "A"): 202, ("full3", "E"): 174, ("full3", "S"): 142,
    ("tail3", "A"): 210, ("tail3", "E"): 181, ("tail3", "S"): 148,      # E, S est.: x1.04 as A
    ("core3", "A"): 83, ("core3", "E"): 57, ("core3", "S"): 166 / 6.6,  # S from the 100-member run
    ("cv", "A"): 42, ("cv", "E"): 29, ("cv", "S"): 13,                  # E, S est.: in-sample core x0.5
    ("core6", "A"): 248, ("core6", "E"): 171, ("core6", "S"): 55,       # E est. x0.69 (3-deg ratio); S est.
    ("core9", "A"): 527, ("core9", "E"): 364, ("core9", "S"): 116,      # E est. x0.69
}
RSS10 = {"full3": 5.7, "tail3": 6.4, "core3": 4.2, "cv": 2.1, "core6": 20.7, "core9": 44.6}
MEMBER_GB = {"full3": 0.0316, "tail3": 0.0316, "core3": 0.0316, "cv": 0.0316, "core6": 0.126, "core9": 0.285}
SCALE = {"full3": 9.5, "tail3": 9.5, "core3": 9.0, "cv": 9.0, "core6": 9.0, "core9": 9.0}
LOAD = (2.3, 3.6)


def t100_h(cls, reg):
    if (cls, reg) == ("core3", "S"):
        return 166 / 3600                                       # measured 100-member run
    return T10[(cls, reg)] * SCALE[cls] / 3600


def peak_gb(cls):
    return RSS10[cls] + 90 * MEMBER_GB[cls]


# (group, runs per region, class under full scoring, class under selective scoring)
GROUPS_IN = [
    ("Naive (X2 dry hours)", 1, "full3", "full3"),
    ("Ablations: no month / no coupling / no diurnal", 3, "full3", "core3"),
    ("Parameter sensitivity: g 6, 24; k 5, 12; two phi", 6, "full3", "core3"),
    ("Domain 6 deg", 1, "full6", "core6"),
    ("Domain 9 deg", 1, "full9", "core9"),
    ("Upper-tail modes: tail, all", 2, "tail3", "tail3"),
]
TAIL_FULL, TAIL_SLIM = 13, 5
X8_FULL, X8_SLIM = 2, 3          # full plan: "hourly" counted among the 13 variants
CV = [("CV Full (R3)", 4), ("CV Naive (X4)", 4), ("CV No-transition", 4)]
# full-score 6/9-degree runs (plan A only): the measured core run divided by the share of time
# that is not spatial-structure / continuity scoring in the cProfile pilots (6 deg 17 %, 9 deg 25 %)
FULL69 = {"full6": ("core6", 1 / (1 - 0.17)), "full9": ("core9", 1 / (1 - 0.25))}
RSS_FULL69 = {"full6": 20.7 + 90 * 0.126, "full9": 45.9 + 90 * 0.285}


def cost(cls, reg):
    if cls in FULL69:
        base, f = FULL69[cls]
        return t100_h(base, reg) * f, RSS_FULL69[cls]
    return t100_h(cls, reg), peak_gb(cls)


def plan(name, tail_n, x8_n, selective):
    rows = []
    for g, n, cf, cs in GROUPS_IN:
        cls = cs if selective else cf
        for reg in "AES":
            h, gb = cost(cls, reg)
            rows.append((name, g, reg, n, cls, h, gb))
    for g, n in (("Upper-tail sensitivity", tail_n), ("X8 time mapping x geometry", x8_n)):
        for reg in "AES":
            h, gb = cost("tail3", reg)
            rows.append((name, g, reg, n, "tail3", h, gb))
    for g, n in CV:
        cls = "cv" if selective else "cv_full"
        for reg in "AES":
            h, gb = (cost("cv", reg) if selective
                     else (t100_h("cv", reg) * t100_h("full3", reg) / t100_h("core3", reg), peak_gb("cv") + 1))
            rows.append((name, g, reg, n, cls, h, gb))
    return rows


POST_CORE_H = 8.0   # expA correlation/ARF (~2), IDF from member stores (~3), D1, X6, bootstrap, figures (~3)

plans = {
    "A full scope, full scores": plan("A", TAIL_FULL, X8_FULL, False),
    "B full scope, selective scores": plan("B", TAIL_FULL, X8_FULL, True),
    "C slim scope, selective scores (recommended)": plan("C", TAIL_SLIM, X8_SLIM, True),
}
with OUT.open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["plan", "group", "region", "runs", "class", "t100_low_load_h", "peak_gb_per_run"])
    for rows in plans.values():
        for r in rows:
            w.writerow([*r[:5], round(r[5], 3), round(r[6], 1)])

for name, rows in plans.items():
    runs = sum(r[3] for r in rows)
    base = sum(r[3] * r[5] for r in rows)
    lo, hi = base * LOAD[0], base * LOAD[1]
    longest = max(r[5] for r in rows)
    biggest = max(r[6] for r in rows)
    print(f"{name}: {runs} new runs; low-load sum {base:.1f} h; "
          f"core-h {lo + POST_CORE_H:.0f}-{hi + POST_CORE_H:.0f} (incl. {POST_CORE_H:.0f} post); "
          f"wall: 16 at once {hi / 16:.1f} h, 8 at once {lo / 8:.1f} h (+ ~1 h tail of the schedule); "
          f"longest run {longest * LOAD[1]:.1f} h; largest run {biggest:.0f} GB")
    by = {}
    for r in rows:
        by.setdefault(r[1], [0, 0.0])
        by[r[1]][0] += r[3]; by[r[1]][1] += r[3] * r[5]
    for g, (n, h) in by.items():
        print(f"    {g:48s} {n:3d} runs  {h * LOAD[0]:6.1f}-{h * LOAD[1]:6.1f} core-h")
