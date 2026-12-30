#!/usr/bin/env python
"""X7 areal reduction factors and correlation-distance, R3 members, against v5.

Inputs: audit/revision/runs_x7/expA/<region>/metrics_<d>deg.json (expA_domain_size.py metrics on
the X7 members, checked identical to the X7 / official R3 runs) and projects/expA/<region>/ (v5).
Writes audit/revision/results_x7/arf.csv (ARF per duration and square side, observed / synthetic,
X7 and v5), corr.csv (correlation of 1- and 3-day totals at selected distances) and a preview
figure fig_x7_arf.png/.pdf.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
X7 = ROOT / "audit/revision/runs_x7/expA"
V5 = ROOT / "projects/expA"
OUT = ROOT / "audit/revision/results_x7"
REGIONS = {"amazon": "Amazon", "saudi": "Saudi Arabia", "europe": "Europe"}
DIST = (37.5, 112.5, 212.5, 312.5)


def load(base, region, d):
    p = base / region / f"metrics_{d}deg.json"
    return json.loads(p.read_text()) if p.exists() else None


def main():
    arf, corr = [], []
    for region in REGIONS:
        for side in (3, 6, 9):
            x, v = load(X7, region, side), load(V5, region, side)
            if x is None:
                print(f"[arf] missing X7 {region} {side}deg")
                continue
            for dd in map(str, x["durations_h"]):
                for L in map(str, x["square_sides_cells"]):
                    o, s = x["arf"]["obs"][dd][L], x["arf"]["syn"][dd][L]
                    arf.append(dict(region=region, domain_deg=side, duration_h=int(dd), side_cells=int(L),
                                    side_km=int(L) * 11.1, arf_obs=o["arf"], arf_syn=s["arf"],
                                    obs_year_p05=o["year_ratio_p05_p95"][0], obs_year_p95=o["year_ratio_p05_p95"][1],
                                    arf_syn_v5=v["arf"]["syn"][dd][L]["arf"] if v else None,
                                    arf_obs_v5=v["arf"]["obs"][dd][L]["arf"] if v else None))
            km = np.array(x["distance_km"])
            for n in ("24", "72"):
                for dist in DIST:
                    i = int(np.argmin(abs(km - dist)))
                    corr.append(dict(region=region, domain_deg=side, total_h=int(n), distance_km=float(km[i]),
                                     corr_obs=x["corr"]["obs"][n][i], corr_syn=x["corr"]["syn"][n][i],
                                     corr_syn_v5=v["corr"]["syn"][n][i] if v else None))
    A, C = pd.DataFrame(arf), pd.DataFrame(corr)
    OUT.mkdir(parents=True, exist_ok=True)
    A.to_csv(OUT / "arf.csv", index=False)
    C.to_csv(OUT / "corr.csv", index=False)
    pd.set_option("display.width", 220)
    if len(A):
        a = A[(A.duration_h.isin([1, 24])) & (A.side_cells.isin([10, 30, 90]))]
        print(a.round(3).to_string(index=False))
    if len(C):
        print(C.round(3).to_string(index=False))
    if not len(A):
        return
    # preview: 24-h ARF against square side, observed / X7 / v5, per region (largest domain)
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.2), constrained_layout=True)
    for j, (region, name) in enumerate(REGIONS.items()):
        ax = axes[j]
        g = A[(A.region == region)]
        if g.empty:
            continue
        side = g.domain_deg.max()
        for dd, c in ((1, "#7f7f7f"), (24, "#000000"), (72, "#2a9d8f")):
            h = g[(g.domain_deg == side) & (g.duration_h == dd)].sort_values("side_km")
            ax.plot(h.side_km, h.arf_obs, "o-", color=c, ms=3, label=f"Observed {dd} h")
            ax.plot(h.side_km, h.arf_syn, "s--", color=c, ms=3, mfc="none", label=f"R3 {dd} h")
            if h.arf_syn_v5.notna().any():
                ax.plot(h.side_km, h.arf_syn_v5, ":", color=c, lw=1, label=f"v5 {dd} h")
        ax.set_xscale("log"); ax.set_ylim(0, 1.05); ax.grid(color="#e6e6e6", lw=0.6)
        ax.set_title(f"{name}, {side}°", fontweight="bold", loc="left")
        ax.text(-0.12, 1.04, "abc"[j], transform=ax.transAxes, fontweight="bold", fontsize=10)
        ax.set_xlabel("Square side (km)")
        if j == 0:
            ax.set_ylabel("Areal reduction factor"); ax.legend(frameon=False, fontsize=6, ncol=1)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"fig_x7_arf.{ext}", dpi=200)


if __name__ == "__main__":
    main()
