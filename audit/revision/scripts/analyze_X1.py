#!/usr/bin/env python
"""R5 / R6 (X1b / X1c) against R3 and R0, as fixed in preregistration.md §6.

Inputs : audit/revision/runs_x1/<region>_<run>/members/*, observed records and catalogues
Outputs: audit/revision/results_x1/
  x1_metrics.csv        every metric, value, 24-member equal-length band, observed value
  x1_snap_process.csv   rejection / redraw / fallback / month statistics per run
  x1_gap_bins.csv       gap frequencies in 13-24 / 25-36 / 37-48 / 49-60 h, token and event level
  x1_decision.csv       the §6 criteria for R5 and R6
  x1_gaps.png / .pdf    internal diagnostic: gap histograms 13-72 h and ECDFs
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import ks_2samp, spearmanr  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))
import ensemble_eval as EE  # noqa: E402

PROJ = {"amazon": "amazon_gap12", "saudi": "saudi_v3", "europe": "europe_v3"}
NAMES = {"amazon": "Amazon", "saudi": "Saudi Arabia", "europe": "Central Europe"}
RUNS = ["R0", "R3", "R5", "R6"]
RUNDIR = ROOT / "audit/revision/runs_x1"
OUT = ROOT / "audit/revision/results_x1"
OUT.mkdir(parents=True, exist_ok=True)
TAU, NCELL, HPY = 0.1, 900, 8766.0
SIM_T = np.arange(np.datetime64("2020-01-01T00"), np.datetime64("2021-01-01T00"), np.timedelta64(1, "h"))
SIM_HOUR = (SIM_T.astype("int64") % 24).astype(int)
RNG = np.random.default_rng(20261214)
BINS = [(13, 24), (25, 36), (37, 48), (49, 60)]
COL = {"obs": "#000000", "R0": "#9c9c9c", "R3": "#257de0", "R5": "#f47230", "R6": "#00b894"}
LS = {"obs": "-", "R0": ":", "R3": "-", "R5": "--", "R6": "-."}


def dry_gaps_events(df, by="member"):
    """Dry hours between consecutive events (end_time = last wet hour)."""
    out = []
    groups = df.groupby(by) if by else [(0, df)]
    for _, g in groups:
        s = pd.to_datetime(g["start_time"]).values
        e = pd.to_datetime(g["end_time"]).values
        out.append(((s[1:] - e[:-1]) / np.timedelta64(1, "h")) - 1.0)
    return np.concatenate(out)


def hist_ks(c1, c2):
    a = np.cumsum(c1) / c1.sum(); b = np.cumsum(c2) / c2.sum()
    n = max(len(a), len(b))
    a = np.pad(a, (0, n - len(a)), constant_values=1.0); b = np.pad(b, (0, n - len(b)), constant_values=1.0)
    return float(np.abs(a - b).max())


def hist_quantile(c, q):
    cdf = np.cumsum(c) / c.sum()
    return int(np.searchsorted(cdf, q))


def bin_freq(g):
    return {f"{a}-{b}h": float(((g >= a) & (g <= b)).mean()) for a, b in BINS}


metrics, proc, bins_rows, fig_data = [], [], [], {}
for region, proj in PROJ.items():
    project = ROOT / "projects" / proj
    cat = EE._find_typed_catalog(project).sort_values("start_time").reset_index(drop=True)
    o = np.load(ROOT / f"audit/rainforge_v1/replay/obs_{region}.npz")
    ot = o["time"].astype("datetime64[h]")
    oh = (ot.astype("int64") % 24).astype(int)
    oy = ot.astype("datetime64[Y]").astype(int) + 1970
    occ_obs = np.array([(o["dm"][oh == h] > TAU).mean() for h in range(24)])
    obs_gaps = dry_gaps_events(cat, by=None)
    obs_cube = EE._load_obs(project)
    vals = obs_cube.values
    oyears = pd.to_datetime(obs_cube.time.values).year.to_numpy()
    obs_spells = sum(np.pad(h_, (0, 8785 - len(h_))) for h_ in
                     (EE.cell_dry_spell_hist(np.nan_to_num(vals[oyears == y], nan=0.0) > TAU) for y in np.unique(oyears)))
    del vals
    obs = {"events_per_yr": len(cat) / 24.0, "wet_fraction": o["n_wet"].sum() / o["n_valid"].sum(),
           "annual_mm": o["dm"].mean() * HPY, "diurnal_rmse": 0.0,
           "event_duration_mean_h": float(cat["duration_hours"].mean()), "merges_per_yr": 0.0,
           **{f"event_gap_{k}": v for k, v in bin_freq(obs_gaps).items()}}
    fig_data[(region, "obs")] = obs_gaps
    bins_rows.append(dict(region=region, run="obs", level="catalogue", n=len(obs_gaps), **bin_freq(obs_gaps)))

    for run in RUNS:
        d = RUNDIR / f"{region}_{run}" / "members"
        tok = pd.read_parquet(d / "tokens.parquet").sort_values(["member", "event_id"]).reset_index(drop=True)
        ev = pd.read_parquet(d / "events.parquet").sort_values(["member", "start_time"]).reset_index(drop=True)
        hz = np.load(d / "hourly.npz"); members = hz["members"]; dm = hz["dm"]; n_wet = hz["n_wet"]
        spells = np.load(d / "cell_dry_spells.npz")["hist"]
        n = len(members)
        nxt = tok[tok.event_id > 0]
        final_gap = nxt["gap_before_hours"].to_numpy(float)
        first_gap = nxt["trace_sampled_gap_h"].to_numpy(float)
        acc = pd.to_numeric(nxt.get("trace_snap_accepted_gap_h"), errors="coerce") if "trace_snap_accepted_gap_h" in nxt else None
        accepted_gap = np.where(np.isfinite(acc.to_numpy(float)), acc.to_numpy(float), first_gap) if acc is not None else first_gap
        ev_gaps = dry_gaps_events(ev)
        fig_data[(region, run)] = ev_gaps
        fig_data[(region, run, "token")] = final_gap
        for lvl, g in (("token: first draw", first_gap), ("token: accepted", accepted_gap),
                       ("token: final (after alignment)", final_gap), ("re-extracted event", ev_gaps)):
            bins_rows.append(dict(region=region, run=run, level=lvl, n=len(g), share_below_13h=float((g < 13).mean()),
                                  **bin_freq(g)))

        # snapping process
        def b(col):
            return nxt[col].map(lambda v: v in (True, "True")) if col in nxt else pd.Series(False, index=nxt.index)
        rej, fb = b("trace_snap_first_rejected"), b("trace_snap_fallback")
        draws = pd.to_numeric(nxt.get("trace_snap_gap_draws"), errors="coerce") if "trace_snap_gap_draws" in nxt else pd.Series(1.0, index=nxt.index)
        mrej = pd.to_numeric(nxt.get("trace_snap_month_rejections"), errors="coerce") if "trace_snap_month_rejections" in nxt else pd.Series(0.0, index=nxt.index)
        drej = pd.to_numeric(nxt.get("trace_snap_dry_rejections"), errors="coerce") if "trace_snap_dry_rejections" in nxt else pd.Series(0.0, index=nxt.index)
        redraws = (draws.fillna(1) - 1).sum()
        final_m = pd.to_datetime(tok["start_time"]).dt.month.astype(str)
        proc.append(dict(region=region, run=run, tokens_after_first=len(nxt),
                         first_rejection_rate=float(rej.mean()),
                         mean_draws_all=float(draws.fillna(1).mean()),
                         mean_draws_rejected=float(draws[rej].mean()) if rej.any() else np.nan,
                         fallback_rate_all=float(fb.mean()), fallback_rate_rejected=float(fb[rej].mean()) if rej.any() else np.nan,
                         redraws_total=float(redraws),
                         month_rejection_share_of_redraws=float(mrej.fillna(0).sum() / redraws) if redraws else np.nan,
                         dry_rejection_share_of_redraws=float(drej.fillna(0).sum() / redraws) if redraws else np.nan,
                         attr_month_ne_final=float((tok["trace_attr_period"].astype(str) != final_m).mean()),
                         tentative_month_ne_final=float((tok["trace_tentative_period"].astype(str) != final_m).mean())))

        # per-member quantities for the bands
        occ = np.array([[(dm[k][SIM_HOUR == h] > TAU).mean() for h in range(24)] for k in range(n)])
        pm = {"events_per_yr": ev.groupby("member").size().reindex(members, fill_value=0).to_numpy(float),
              "wet_fraction": n_wet.sum(axis=1) / (dm.shape[1] * NCELL),
              "annual_mm": dm.mean(axis=1) * HPY,
              "diurnal_rmse": np.sqrt(((occ - occ_obs) ** 2).mean(axis=1)),
              "event_duration_mean_h": ev.groupby("member")["duration_hours"].mean().reindex(members).to_numpy(float),
              "merges_per_yr": (tok.groupby("member").size().reindex(members, fill_value=0)
                                - ev.groupby("member").size().reindex(members, fill_value=0)).to_numpy(float)}
        evg = {m: dry_gaps_events(g) for m, g in ev.groupby("member")}
        mpos = list(members)

        def stat(idx):
            s = {k: float(np.nanmean(v[idx])) for k, v in pm.items()}
            g = np.concatenate([evg[mpos[i]] for i in idx])
            s.update({f"event_gap_{k}": v for k, v in bin_freq(g).items()})
            return s
        full = stat(np.arange(n))
        draws_b = [stat(RNG.integers(0, n, 24)) for _ in range(1000)]
        for k, v in full.items():
            arr = np.array([dd[k] for dd in draws_b])
            lo, hi = np.nanpercentile(arr, [5, 95])
            metrics.append(dict(region=region, run=run, metric=k, value=v, band_lo=lo, band_hi=hi, obs=obs[k],
                                obs_in_band=bool(lo <= obs[k] <= hi)))
        # distribution distances (no bands)
        e = occ.mean(axis=0) - occ_obs
        extra = {"event_gap_KS": float(ks_2samp(ev_gaps, obs_gaps).statistic),
                 "event_duration_KS": float(ks_2samp(ev["duration_hours"], cat["duration_hours"]).statistic),
                 "cell_dry_spell_KS": hist_ks(spells.sum(axis=0), obs_spells),
                 "cell_dry_spell_p50_h": hist_quantile(spells.sum(axis=0), 0.5),
                 "cell_dry_spell_p90_h": hist_quantile(spells.sum(axis=0), 0.9),
                 "diurnal_ens_bias2": float(e.mean() ** 2), "diurnal_ens_shape": float(((e - e.mean()) ** 2).mean()),
                 "diurnal_member_var": float(((occ - occ.mean(axis=0)) ** 2).mean())}
        ra, rb, da_, db_ = [], [], [], []
        for _, g in tok.groupby("member"):
            r = g["areal_depth_mm"].to_numpy(); ra.append(r[:-1]); rb.append(r[1:])
        for _, g in ev.groupby("member"):
            r = (g["total_volume"] / NCELL).to_numpy(); da_.append(r[:-1]); db_.append(r[1:])
        extra["token_rain_spearman"] = float(spearmanr(np.concatenate(ra), np.concatenate(rb))[0])
        extra["event_rain_spearman"] = float(spearmanr(np.concatenate(da_), np.concatenate(db_))[0])
        obs_extra = {"cell_dry_spell_p50_h": hist_quantile(obs_spells, 0.5), "cell_dry_spell_p90_h": hist_quantile(obs_spells, 0.9),
                     "event_rain_spearman": float(spearmanr((cat.total_volume / NCELL).to_numpy()[:-1],
                                                            (cat.total_volume / NCELL).to_numpy()[1:])[0])}
        for k, v in extra.items():
            metrics.append(dict(region=region, run=run, metric=k, value=v, obs=obs_extra.get(k, np.nan)))

met = pd.DataFrame(metrics); met.to_csv(OUT / "x1_metrics.csv", index=False)
pr = pd.DataFrame(proc); pr.to_csv(OUT / "x1_snap_process.csv", index=False)
bn = pd.DataFrame(bins_rows); bn.to_csv(OUT / "x1_gap_bins.csv", index=False)

# ── §6 decision ─────────────────────────────────────────────────────────────
dec = []
for region in PROJ:
    m = met[met.region == region].set_index(["run", "metric"])
    def v(run, k): return float(m.loc[(run, k), "value"])
    def obs_(k): return float(m.loc[("R3", k), "obs"])
    def delta(k): return 0.5 * float(m.loc[("R3", k), "band_hi"] - m.loc[("R3", k), "band_lo"])
    for run in ("R5", "R6"):
        c = {}
        c["1_merges_lt_1"] = v(run, "merges_per_yr") < 1.0
        c["2_event_bias_half_of_R3"] = abs(v(run, "events_per_yr") - obs_("events_per_yr")) < 0.5 * abs(v("R3", "events_per_yr") - obs_("events_per_yr"))
        c["3_gap_KS_not_worse_0.02"] = v(run, "event_gap_KS") <= v("R3", "event_gap_KS") + 0.02
        k = "event_gap_25-36h"
        c["4_gap_25_36_not_worse_0.02"] = abs(v(run, k) - obs_(k)) <= abs(v("R3", k) - obs_(k)) + 0.02
        ok5 = True
        for kk in ("diurnal_rmse", "wet_fraction", "annual_mm"):
            ok5 &= abs(v(run, kk) - obs_(kk)) <= abs(v("R3", kk) - obs_(kk)) + delta(kk)
        for kk in ("cell_dry_spell_KS", "event_duration_KS"):
            ok5 &= v(run, kk) <= v("R3", kk) + 0.02
        c["5_other_not_worse"] = bool(ok5)
        dec.append(dict(region=region, run=run, **c, all_pass=all(c.values())))
dd = pd.DataFrame(dec); dd.to_csv(OUT / "x1_decision.csv", index=False)

# ── figure ──────────────────────────────────────────────────────────────────
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#888888"})
fig, axes = plt.subplots(3, 3, figsize=(11, 8.5), constrained_layout=True)
edges = np.arange(12.5, 72.6, 1.0)
for j, region in enumerate(PROJ):
    for row, key in ((0, None), (1, "token")):
        ax = axes[row, j]
        for run in ["obs"] + RUNS:
            if run == "R0":
                continue
            g = fig_data[(region, "obs")] if run == "obs" else fig_data[(region, run, key) if key else (region, run)]
            h, _ = np.histogram(g, bins=edges)
            ax.step(edges[:-1] + 0.5, h / len(g), where="mid", color=COL[run], ls=LS[run], lw=1.6 if run == "obs" else 1.2,
                    label="Observed (catalogue)" if run == "obs" else run)
        for x in (24, 48, 72):
            ax.axvline(x, color="#dddddd", lw=0.6, zorder=0)
        ax.set_xlim(12, 73)
        ax.set_xlabel("Dry gap (h)")
        if j == 0:
            ax.set_ylabel(("Re-extracted events" if row == 0 else "Tokens, after alignment") + "\nfraction of all gaps per 1 h")
        if row == 0:
            ax.set_title(NAMES[region], fontweight="bold", loc="left")
        if j == 0 and row == 0:
            ax.legend(frameon=False, fontsize=7)
        ax.text(-0.13, 1.03, "abcdefghi"[row * 3 + j], transform=ax.transAxes, fontweight="bold", fontsize=10)
    ax = axes[2, j]
    for run in ["obs"] + RUNS:
        g = np.sort(fig_data[(region, "obs")] if run == "obs" else fig_data[(region, run)])
        ax.plot(np.clip(g, 0.5, None), np.arange(1, len(g) + 1) / len(g), color=COL[run], ls=LS[run],
                lw=1.6 if run == "obs" else 1.2, label="Observed" if run == "obs" else run)
    ax.set_xscale("log"); ax.set_xlabel("Dry gap between re-extracted events (h, log)")
    if j == 0:
        ax.set_ylabel("ECDF"); ax.legend(frameon=False, fontsize=7, loc="lower right")
    ax.text(-0.13, 1.03, "ghi"[j], transform=ax.transAxes, fontweight="bold", fontsize=10)
fig.suptitle("Internal diagnostic: dry gaps under onset-alignment rules (R3 nearest, R5 min 13 h, R6 redraw; R0 = v5 in ECDF)",
             fontsize=9, x=0.01, ha="left")
fig.savefig(OUT / "x1_gaps.png", dpi=170); fig.savefig(OUT / "x1_gaps.pdf")

pd.set_option("display.width", 260)
keys = ["events_per_yr", "merges_per_yr", "event_gap_KS", "event_gap_25-36h", "event_duration_mean_h", "event_duration_KS",
        "cell_dry_spell_KS", "wet_fraction", "annual_mm", "diurnal_rmse"]
t = met[met.metric.isin(keys)].pivot_table(index=["region", "metric"], columns="run", values="value")
t["obs"] = met[met.metric.isin(keys)].groupby(["region", "metric"]).obs.first()
print(t.round(4).to_string())
print(pr.round(4).to_string(index=False))
print(bn.round(4).to_string(index=False))
print(dd.to_string(index=False))
