#!/usr/bin/env python
"""R7 counterfactual (diagnostic only, no new fields are generated).

Three diurnal occurrence curves per region, area-mean rainfall > 0.1 mm/h, same denominator
(all hours of the 2020 calendar of every member, i.e. the actual-curve denominator):
  R3 actual         the R3 members as generated
  R7 actual         the R7 members as generated
  R7 phase-restored the same R7 wet hours (same source events, durations, intensities and
                    hourly contributions), each moved from its actual clock hour to the clock
                    hour it had in its source event: hour j of a token is written from hour j of
                    its source (all tokens: hourly mapping, no dropped leading hours, duration
                    ratio 1), so its original clock hour is (source start hour + j) mod 24.
The same restoration applied to R3 must return the R3 curve (alignment puts every source on its
own clock): a check of the bookkeeping.

Offsets: delta = actual onset hour - source start hour, wrapped to -12..+11 h. Distributions with
three weights: token-equal, duration (hours written), and area-occurrence (wet hours of the token).
First-harmonic attenuation factor |sum w exp(2 pi i delta / 24)| / sum w for each weighting; it is
the factor by which the 24-h harmonic of a set of identical sinusoidal events would shrink, not a
prediction of the max-min amplitude.

Outputs: audit/revision/results_r7/r7_phase_restored_curves.csv, r7_phase_restored_summary.csv,
         r7_offset_weights.csv, fig_r7_phase_restored.png/.pdf
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))
import ensemble_eval as EE  # noqa: E402

PROJ = {"amazon": "amazon_gap12", "saudi": "saudi_v3", "europe": "europe_v3"}
NAMES = {"amazon": "Amazon", "saudi": "Saudi Arabia", "europe": "Central Europe"}
OUT = ROOT / "audit/revision/results_r7"
TAU = 0.1
H = np.arange(8784) % 24
DEN = np.bincount(H, minlength=24).astype(float)          # 366 hours per clock hour per member


def harmonic1(c):
    """Amplitude and peak hour of the 24-h harmonic of a curve."""
    z = np.sum(c * np.exp(-2j * np.pi * np.arange(24) / 24)) * 2 / 24
    return float(np.abs(z)), float((-np.angle(z)) * 24 / (2 * np.pi) % 24)


def curve_stats(c, o):
    e = c - o
    return dict(amp_maxmin=float(c.max() - c.min()), mean=float(c.mean()),
                h1_amp=harmonic1(c)[0], h1_peak_h=harmonic1(c)[1],
                rmse_vs_obs=float(np.sqrt((e ** 2).mean())), shape_mse_vs_obs=float(((e - e.mean()) ** 2).mean()))


def run_curves(region, run, base, src_hour):
    d = ROOT / f"audit/revision/{base}/{region}_{run}/members"
    z = np.load(d / "hourly.npz"); members = list(z["members"]); wet = z["dm"] > TAU
    tok = pd.read_parquet(d / "tokens.parquet")
    act = np.zeros(24); res = np.zeros(24); outside = 0
    offs, w_dur, w_occ = [], [], []
    for k, m in enumerate(members):
        covered = np.zeros(8784, bool)
        for t in tok[tok.member == m].itertuples():
            a, b = int(t.start_idx), int(t.start_idx + t.hours_written)
            if b <= a:
                continue
            covered[a:b] = True
            s0 = int(src_hour[int(t.inst_source_event_id)])
            hh = (s0 + np.arange(b - a)) % 24                     # original clock hours
            ww = wet[k, a:b]
            np.add.at(res, hh[ww], 1.0)
            delta = (H[a] - s0 + 12) % 24 - 12
            offs.append(delta); w_dur.append(b - a); w_occ.append(int(ww.sum()))
        np.add.at(act, H[wet[k]], 1.0)
        outside += int((wet[k] & ~covered).sum())
    n = len(members)
    return act / (DEN * n), res / (DEN * n), outside, np.array(offs), np.array(w_dur, float), np.array(w_occ, float)


curves, summ, offrows = [], [], []
fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), constrained_layout=True)
for j, (region, proj) in enumerate(PROJ.items()):
    cat = EE._find_typed_catalog(ROOT / "projects" / proj)
    src_hour = dict(zip(cat["event_id"].astype(int), pd.to_datetime(cat["start_time"]).dt.hour))
    o = np.load(ROOT / f"audit/rainforge_v1/replay/obs_{region}.npz")
    oh = (o["time"].astype("datetime64[h]").astype("int64") % 24).astype(int)
    O = np.array([(o["dm"][oh == h] > TAU).mean() for h in range(24)])
    r3a, r3r, out3, off3, wd3, wo3 = run_curves(region, "R3", "runs_x1", src_hour)
    r7a, r7r, out7, off7, wd7, wo7 = run_curves(region, "R7", "runs_r7", src_hour)
    sets = {"observed": O, "R3 actual": r3a, "R3 phase-restored (check)": r3r,
            "R7 actual": r7a, "R7 phase-restored": r7r}
    for lab, c in sets.items():
        summ.append(dict(region=region, curve=lab, **curve_stats(c, O)))
        curves += [dict(region=region, curve=lab, hour=h, occurrence=float(c[h])) for h in range(24)]
    a3, a7, a7r = (sets[k].max() - sets[k].min() for k in ("R3 actual", "R7 actual", "R7 phase-restored"))
    h3, h7, h7r = (harmonic1(sets[k])[0] for k in ("R3 actual", "R7 actual", "R7 phase-restored"))
    summ.append(dict(region=region, curve="share of the R3 -> R7 amplitude loss recovered by phase restoration",
                     amp_maxmin=(a7r - a7) / (a3 - a7), h1_amp=(h7r - h7) / (h3 - h7)))
    for run, off, wd, wo, outside in (("R3", off3, wd3, wo3, out3), ("R7", off7, wd7, wo7, out7)):
        for wname, w in (("token", np.ones_like(wd)), ("duration", wd), ("occurrence", wo)):
            att = float(np.abs(np.sum(w * np.exp(2j * np.pi * off / 24))) / w.sum())
            absd = np.abs(off)
            offrows.append(dict(region=region, run=run, weight=wname, n_tokens=len(off),
                                exact=float(w[absd == 0].sum() / w.sum()), le1=float(w[absd <= 1].sum() / w.sum()),
                                le2=float(w[absd <= 2].sum() / w.sum()), le3=float(w[absd <= 3].sum() / w.sum()),
                                gt6=float(w[absd > 6].sum() / w.sum()),
                                mean_abs_offset_h=float(np.sum(w * absd) / w.sum()),
                                h1_attenuation_factor=att, wet_hours_outside_tokens=outside))
    ax = axes[j]
    for lab, col, ls in (("observed", "#000000", "-"), ("R3 actual", "#257de0", "-"),
                         ("R7 actual", "#7b61ff", "--"), ("R7 phase-restored", "#f47230", ":")):
        ax.plot(range(24), sets[lab], color=col, ls=ls, lw=1.6 if lab == "observed" else 1.3, label=lab)
    ax.set_title(NAMES[region], loc="left", fontweight="bold")
    ax.set_xlabel("Hour (UTC)"); ax.set_xticks(range(0, 24, 6))
    ax.text(-0.12, 1.04, "abc"[j], transform=ax.transAxes, fontweight="bold", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel("Area-mean wet occurrence"); axes[0].legend(frameon=False, fontsize=7)
fig.suptitle("Internal diagnostic: R7 wet hours moved back to their source clock hours (counterfactual, no new fields)",
             fontsize=8, x=0.01, ha="left")
fig.savefig(OUT / "fig_r7_phase_restored.png", dpi=160); fig.savefig(OUT / "fig_r7_phase_restored.pdf")
pd.DataFrame(curves).to_csv(OUT / "r7_phase_restored_curves.csv", index=False)
s = pd.DataFrame(summ); s.to_csv(OUT / "r7_phase_restored_summary.csv", index=False)
w = pd.DataFrame(offrows); w.to_csv(OUT / "r7_offset_weights.csv", index=False)
pd.set_option("display.width", 220)
print(s.round(4).to_string(index=False)); print(w.round(4).to_string(index=False))
