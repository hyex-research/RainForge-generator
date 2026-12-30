#!/usr/bin/env python
"""Why onset alignment distorts the dry-gap distribution (diagnostic for R5/R6 failure).

The sampler draws a gap g0 from the empirical pool, then moves the onset to the target
start hour h of the attribute row. The realised gap therefore has the residue
    r = (h - hour(previous end)) mod 24,
fixed by the previous event and the attribute row, not by g0. Alignment keeps g0's
size but swaps its residue for r, a shift of up to +-12 h (R3), or up to +24 h when the
nearest candidate is too short (R5).

This script compares
  P_obs(r)   residue distribution of observed consecutive gaps (catalogue, dry hours),
  P_ind(r)   the same if the end hour and the next start hour were independent
             (convolution of the observed end-hour and start-hour marginals),
  P_sim(r)   residue faced by the sampler in R3 (runs_x1/<region>_R3 tokens, after the first).
It also gives the analytic expectation of a sampler that draws g directly from the gap
pool of the same gap month restricted to the residue r ("phase-consistent draw", no
alignment step): for every R3 token the conditional pool is averaged. This is an
expectation from the observed pool and the R3 residues, not a model run.

Outputs: audit/revision/results_x1/phase_residue.csv, phase_residue_bins.csv, phase_residue.png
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
OUT = ROOT / "audit/revision/results_x1"
BINS = [(13, 24), (25, 36), (37, 48), (49, 60)]


def tvd(p, q):
    return 0.5 * float(np.abs(p - q).sum())


def wks(vals_a, w_a, vals_b, w_b):
    """KS distance between two weighted discrete samples."""
    grid = np.union1d(vals_a, vals_b)
    def cdf(v, w):
        o = np.argsort(v); v, w = v[o], w[o] / w.sum()
        return np.interp(grid, v, np.cumsum(w), left=0.0, right=1.0) if len(v) else np.zeros_like(grid)
    # step CDF: use searchsorted
    def step(v, w):
        o = np.argsort(v); v, w = v[o], np.cumsum(w[o]) / w.sum()
        idx = np.searchsorted(v, grid, side="right") - 1
        return np.where(idx >= 0, w[np.clip(idx, 0, None)], 0.0)
    return float(np.abs(step(vals_a, w_a) - step(vals_b, w_b)).max())


rows, bin_rows, figd = [], [], {}
for region, proj in PROJ.items():
    cat = EE._find_typed_catalog(ROOT / "projects" / proj).sort_values("start_time").reset_index(drop=True)
    s = pd.to_datetime(cat["start_time"]); e = pd.to_datetime(cat["end_time"])
    gaps = ((s.values[1:] - e.values[:-1]) / np.timedelta64(1, "h") - 1.0).clip(min=0)
    end_excl = e.iloc[:-1] + pd.Timedelta(hours=1)          # first dry hour (= sampler cursor)
    gap_month = end_excl.dt.month.to_numpy()
    r_obs = (s.dt.hour.values[1:] - end_excl.dt.hour.values) % 24
    assert np.all(r_obs == (gaps.astype(int) % 24)), "residue must equal gap mod 24"
    p_obs = np.bincount(r_obs, minlength=24) / len(r_obs)
    pe = np.bincount(end_excl.dt.hour.values, minlength=24) / len(end_excl)
    ps = np.bincount(s.dt.hour.values[1:], minlength=24) / (len(s) - 1)
    p_ind = np.array([sum(pe[a] * ps[(a + r) % 24] for a in range(24)) for r in range(24)])

    tok = pd.read_parquet(ROOT / f"audit/revision/runs_x1/{region}_R3/members/tokens.parquet")
    tok = tok.sort_values(["member", "event_id"]).reset_index(drop=True)
    prev_end = pd.to_datetime(tok.groupby("member")["end_time"].shift(1))
    nxt = tok[tok.event_id > 0].copy()
    pe_n = prev_end[tok.event_id > 0]
    r_sim = ((pd.to_datetime(nxt["start_time"]).dt.hour.values - pe_n.dt.hour.values) % 24).astype(int)
    assert np.all(r_sim == np.round(nxt["gap_before_hours"].to_numpy()).astype(int) % 24)
    p_sim = np.bincount(r_sim, minlength=24) / len(r_sim)
    g0 = nxt["trace_sampled_gap_h"].to_numpy(float)
    p_draw = np.bincount(np.round(g0).astype(int) % 24, minlength=24) / len(g0)

    # phase-consistent draw: for each R3 token, uniform over the gap-month pool with residue r
    gm_tok = (pe_n.dt.month).to_numpy()
    pool_g = gaps.astype(int)
    w = np.zeros(len(pool_g)); n_empty = 0
    for m in range(1, 13):
        in_m = np.flatnonzero(gap_month == m)
        rm = pool_g[in_m] % 24
        cnt_tok = np.bincount(r_sim[gm_tok == m], minlength=24)
        cnt_pool = np.bincount(rm, minlength=24)
        for r in range(24):
            if cnt_tok[r] == 0:
                continue
            if cnt_pool[r] == 0:          # empty class: fall back to all months, same residue
                n_empty += cnt_tok[r]
                sel = np.flatnonzero(pool_g % 24 == r)
            else:
                sel = in_m[rm == r]
            w[sel] += cnt_tok[r] / len(sel)
    w /= w.sum()
    ones = np.ones(len(pool_g))
    ks_pc = wks(pool_g.astype(float), w, pool_g.astype(float), ones)
    # R3 / R5 re-extracted event KS from x1_metrics for reference
    met = pd.read_csv(OUT / "x1_metrics.csv")
    ks_ref = {run: float(met[(met.region == region) & (met.run == run) & (met.metric == "event_gap_KS")].value.iloc[0])
              for run in ("R3", "R5", "R6")}
    rows.append(dict(region=region, n_obs_pairs=len(r_obs), n_R3_tokens=len(r_sim),
                     TVD_obs_vs_independent=tvd(p_obs, p_ind), TVD_obs_vs_R3_residue=tvd(p_obs, p_sim),
                     TVD_obs_vs_R3_first_draw_residue=tvd(p_obs, p_draw),
                     share_tokens_empty_month_class=n_empty / len(r_sim),
                     KS_phase_consistent_expectation_vs_obs=ks_pc, **{f"KS_{k}_events_vs_obs": v for k, v in ks_ref.items()}))
    def bf(v, ww):
        return {f"{a}-{b}h": float(ww[(v >= a) & (v <= b)].sum() / ww.sum()) for a, b in BINS}
    bin_rows.append(dict(region=region, which="observed pool", **bf(pool_g, ones)))
    bin_rows.append(dict(region=region, which="phase-consistent draw (expectation)", **bf(pool_g, w)))
    figd[region] = dict(p_obs=p_obs, p_ind=p_ind, p_sim=p_sim, pool=pool_g, w=w)

df = pd.DataFrame(rows); df.to_csv(OUT / "phase_residue.csv", index=False)
bd = pd.DataFrame(bin_rows); bd.to_csv(OUT / "phase_residue_bins.csv", index=False)
pd.set_option("display.width", 220)
print(df.round(4).T.to_string())
print(bd.round(4).to_string(index=False))

plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(2, 3, figsize=(11, 5.6), constrained_layout=True)
for j, region in enumerate(PROJ):
    d = figd[region]
    a = ax[0, j]
    a.step(range(24), d["p_obs"], where="mid", color="k", lw=1.6, label="Observed pairs")
    a.step(range(24), d["p_ind"], where="mid", color="#9c9c9c", ls=":", lw=1.2, label="Observed, end/start independent")
    a.step(range(24), d["p_sim"], where="mid", color="#257de0", lw=1.2, label="R3 sampler (prev. end, target hour)")
    a.set_title(NAMES[region], loc="left", fontweight="bold")
    a.set_xlabel("Gap residue: (next start hour − first dry hour) mod 24")
    if j == 0:
        a.set_ylabel("Share of gaps"); a.legend(frameon=False, fontsize=7)
    a.text(-0.08, 1.04, "abc"[j], transform=a.transAxes, fontweight="bold", fontsize=10)
    a = ax[1, j]
    edges = np.arange(12.5, 72.6, 1.0)
    h0, _ = np.histogram(d["pool"], bins=edges); h1, _ = np.histogram(d["pool"], bins=edges, weights=d["w"])
    a.step(edges[:-1] + 0.5, h0 / len(d["pool"]), where="mid", color="k", lw=1.6, label="Observed pool")
    a.step(edges[:-1] + 0.5, h1, where="mid", color="#7b61ff", ls="--", lw=1.2, label="Phase-consistent draw (expectation)")
    for x in (24, 48):
        a.axvline(x, color="#dddddd", lw=0.6, zorder=0)
    a.set_xlabel("Dry gap (h)")
    if j == 0:
        a.set_ylabel("Fraction per 1 h"); a.legend(frameon=False, fontsize=7)
    a.text(-0.08, 1.04, "def"[j], transform=a.transAxes, fontweight="bold", fontsize=10)
fig.suptitle("Internal diagnostic: gap residue mod 24 and the expected gap distribution of a phase-consistent draw (not a model run)",
             fontsize=8, x=0.01, ha="left")
fig.savefig(OUT / "phase_residue.png", dpi=160); fig.savefig(OUT / "phase_residue.pdf")
