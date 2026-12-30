#!/usr/bin/env python
"""R7 (phase-conditioned timing) against R3 and R0; preregistration.md §7.

Inputs : runs_x1/<region>_{R0,R3}/members, runs_r7/<region>_R7/members (when present),
         observed catalogues and records.
Outputs: audit/revision/results_r7/
  r7_metrics.csv          metrics: value, 24-member equal-length band (5-95 %), observed value
  r7_gap_bins.csv         event-level gap shares 13-24 / 25-36 / 37-48 / 49-60 h
  r7_sources.csv          source-event diversity (instantiated sources) per run
  r7_timing_process.csv   R7 gap-pool and attribute-row levels, hour offsets
  r7_decision.csv         §7 criteria (only when R7 exists)
  fig_r7_gaps.png/.pdf    gap histogram 13-72 h, full ECDF, gap residue mod 24
  fig_r7_joint.png/.pdf   24x24 joint of (first dry hour after an event, next start hour)
  fig_r7_hours.png/.pdf   start-hour and end-hour (first dry hour) marginals

Definitions (identical to analyze_X1.py where they overlap):
  gap            dry hours between consecutive events of a member, end_time = last wet hour
  end hour       hour of the first dry hour after an event (end_time + 1 h)
  residue        (next start hour - end hour) mod 24 = gap mod 24
  KS (pooled)    two-sample KS of all members' values pooled against the observed values
  TVD            0.5 * sum |p - q| over the 24 (or 24x24) hour classes, pooled
  shape MSE      centred 24-h MSE of the ensemble-mean diurnal occurrence curve (D1 shape term)
  rel. monthly RMSE  RMSE of the ensemble-mean monthly mean rate over the observed mean rate
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import ks_2samp  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))
import ensemble_eval as EE  # noqa: E402

PROJ = {"amazon": "amazon_gap12", "saudi": "saudi_v3", "europe": "europe_v3"}
NAMES = {"amazon": "Amazon", "saudi": "Saudi Arabia", "europe": "Central Europe"}
RUNDIRS = {"R0": ROOT / "audit/revision/runs_x1", "R3": ROOT / "audit/revision/runs_x1",
           "R7": ROOT / "audit/revision/runs_r7"}
OUT = ROOT / "audit/revision/results_r7"
OUT.mkdir(parents=True, exist_ok=True)
TAU, NCELL, HPY = 0.1, 900, 8766.0
SIM_T = np.arange(np.datetime64("2020-01-01T00"), np.datetime64("2021-01-01T00"), np.timedelta64(1, "h"))
SIM_HOUR = (SIM_T.astype("int64") % 24).astype(int)
SIM_MONTH = SIM_T.astype("datetime64[M]").astype(int) % 12 + 1
BINS = [(13, 24), (25, 36), (37, 48), (49, 60)]
COL = {"obs": "#000000", "R0": "#9c9c9c", "R3": "#257de0", "R7": "#7b61ff"}
LS = {"obs": "-", "R0": ":", "R3": "-", "R7": "--"}
N_BOOT, N_EQ = 1000, 24


def events_timing(df, by="member"):
    """gaps, end hours of all events, and (end hour, next start hour) pairs."""
    gaps, eh_all, pairs = [], [], []
    groups = df.groupby(by) if by else [(0, df)]
    for _, g in groups:
        g = g.sort_values("start_time")
        s = pd.to_datetime(g["start_time"]).values
        e = pd.to_datetime(g["end_time"]).values + np.timedelta64(1, "h")       # first dry hour
        eh = ((e.astype("datetime64[h]").astype("int64")) % 24).astype(int)
        sh = ((s.astype("datetime64[h]").astype("int64")) % 24).astype(int)
        gaps.append((s[1:] - e[:-1]) / np.timedelta64(1, "h"))
        eh_all.append(eh)
        pairs.append(np.column_stack([eh[:-1], sh[1:]]))
    return np.concatenate(gaps), np.concatenate(eh_all), np.vstack(pairs)


def hour_dist(h):
    return np.bincount(np.asarray(h, int), minlength=24) / max(len(h), 1)


def joint_dist(pairs):
    j = np.zeros((24, 24))
    np.add.at(j, (pairs[:, 0], pairs[:, 1]), 1.0)
    return j / j.sum()


def joint_dist3(pairs):
    j = np.zeros((8, 8))
    np.add.at(j, (pairs[:, 0] // 3, pairs[:, 1] // 3), 1.0)
    return j / j.sum()


def tvd(p, q):
    return 0.5 * float(np.abs(p - q).sum())


def hist_ks(c1, c2):
    a = np.cumsum(c1) / c1.sum(); b = np.cumsum(c2) / c2.sum()
    n = max(len(a), len(b))
    a = np.pad(a, (0, n - len(a)), constant_values=1.0); b = np.pad(b, (0, n - len(b)), constant_values=1.0)
    return float(np.abs(a - b).max())


def bin_freq(g):
    return {f"{a}-{b}h": float(((g >= a) & (g <= b)).mean()) for a, b in BINS}


def cdist(a, b):
    d = np.abs(np.asarray(a) - np.asarray(b)) % 24
    return np.minimum(d, 24 - d)


def source_diversity(tok, n_catalogue):
    src = tok["inst_source_event_id"].to_numpy()
    rain = tok["areal_depth_mm"].to_numpy(float)
    ok = np.isfinite(src.astype(float))
    src, rain = src[ok].astype(int), rain[ok]
    ids, inv = np.unique(src, return_inverse=True)
    use = np.bincount(inv).astype(float)
    rr = np.bincount(inv, weights=rain)
    p = use / use.sum()
    k = max(1, int(np.ceil(0.01 * n_catalogue)))
    top = np.argsort(use)[::-1][:k]
    return dict(tokens=int(len(src)), distinct_sources=int(len(ids)), catalogue_events=int(n_catalogue),
                effective_sources=float(1.0 / np.sum(p ** 2)),
                top1pct_k=k, top1pct_use_share=float(use[top].sum() / use.sum()),
                top1pct_rain_share=float(rr[top].sum() / rr.sum()),
                max_uses_one_source=int(use.max()), median_uses=float(np.median(use)))


metrics, bins_rows, src_rows, proc_rows, fig = [], [], [], [], {}
present = {}
for region, proj in PROJ.items():
    project = ROOT / "projects" / proj
    cat = EE._find_typed_catalog(project).sort_values("start_time").reset_index(drop=True)
    o = np.load(ROOT / f"audit/rainforge_v1/replay/obs_{region}.npz")
    ot = o["time"].astype("datetime64[h]")
    oh = (ot.astype("int64") % 24).astype(int)
    om = ot.astype("datetime64[M]").astype(int) % 12 + 1
    oy = ot.astype("datetime64[Y]").astype(int) + 1970
    occ_obs = np.array([(o["dm"][oh == h] > TAU).mean() for h in range(24)])
    monthly_obs = np.array([o["dm"][om == m].mean() for m in range(1, 13)])
    mean_rate = float(o["dm"].mean())
    jjas_obs = float(np.mean([o["dm"][(om >= 6) & (om <= 9) & (oy == y)].sum() for y in np.unique(oy)]))
    og, oeh, opairs = events_timing(cat, by=None)
    osh = pd.to_datetime(cat["start_time"]).dt.hour.to_numpy()
    cache = OUT / f"obs_cell_dry_spells_{region}.npy"
    if cache.exists():
        obs_spells = np.load(cache)
    else:
        cube = EE._load_obs(project); vals = cube.values
        yrs = pd.to_datetime(cube.time.values).year.to_numpy()
        obs_spells = sum(np.pad(h_, (0, 8785 - len(h_))) for h_ in
                         (EE.cell_dry_spell_hist(np.nan_to_num(vals[yrs == y], nan=0.0) > TAU) for y in np.unique(yrs)))
        del vals; np.save(cache, obs_spells)
    obs = {"events_per_yr": len(cat) / 24.0, "merges_per_yr": 0.0, "wet_fraction": o["n_wet"].sum() / o["n_valid"].sum(),
           "annual_mm": mean_rate * HPY, "diurnal_rmse": 0.0, "diurnal_shape_mse": 0.0, "rel_monthly_rmse": 0.0,
           "jjas_mm": jjas_obs, "event_duration_mean_h": float(cat["duration_hours"].mean()),
           **{f"event_gap_{k}": v for k, v in bin_freq(og).items()}}
    fig[(region, "obs")] = dict(gaps=og, eh=oeh, sh=osh, pairs=opairs)
    bins_rows.append(dict(region=region, run="obs", n=len(og), **bin_freq(og)))
    p_res_o, p_joint_o, p_joint3_o = hour_dist(og.astype(int) % 24), joint_dist(opairs), joint_dist3(opairs)
    p_sh_o, p_eh_o = hour_dist(osh), hour_dist(oeh)

    for run, base in RUNDIRS.items():
        d = base / f"{region}_{run}" / "members"
        if not (d / "tokens.parquet").exists():
            continue
        present[run] = True
        tok = pd.read_parquet(d / "tokens.parquet").sort_values(["member", "event_id"]).reset_index(drop=True)
        ev = pd.read_parquet(d / "events.parquet").sort_values(["member", "start_time"]).reset_index(drop=True)
        hz = np.load(d / "hourly.npz"); members = list(hz["members"]); dm = hz["dm"]; n_wet = hz["n_wet"]
        spells = np.load(d / "cell_dry_spells.npz")["hist"]
        n = len(members)
        g_all, eh_all, pairs = events_timing(ev)
        sh_all = pd.to_datetime(ev["start_time"]).dt.hour.to_numpy()
        fig[(region, run)] = dict(gaps=g_all, eh=eh_all, sh=sh_all, pairs=pairs)
        bins_rows.append(dict(region=region, run=run, n=len(g_all), **bin_freq(g_all)))

        occ = np.array([[(dm[k][SIM_HOUR == h] > TAU).mean() for h in range(24)] for k in range(n)])
        monthly = np.array([[dm[k][SIM_MONTH == mo].mean() for mo in range(1, 13)] for k in range(n)])
        pm = {"events_per_yr": ev.groupby("member").size().reindex(members, fill_value=0).to_numpy(float),
              "merges_per_yr": (tok.groupby("member").size().reindex(members, fill_value=0)
                                - ev.groupby("member").size().reindex(members, fill_value=0)).to_numpy(float),
              "wet_fraction": n_wet.sum(axis=1) / (dm.shape[1] * NCELL),
              "annual_mm": dm.mean(axis=1) * HPY,
              "diurnal_rmse": np.sqrt(((occ - occ_obs) ** 2).mean(axis=1)),
              "jjas_mm": dm[:, (SIM_MONTH >= 6) & (SIM_MONTH <= 9)].sum(axis=1),
              "event_duration_mean_h": ev.groupby("member")["duration_hours"].mean().reindex(members).to_numpy(float)}
        evg = {m: events_timing(g)[0] for m, g in ev.groupby("member")}

        def stat(idx):
            s = {k: float(np.nanmean(v[idx])) for k, v in pm.items()}
            e = occ[idx].mean(axis=0) - occ_obs
            s["diurnal_shape_mse"] = float(((e - e.mean()) ** 2).mean())
            s["rel_monthly_rmse"] = float(np.sqrt(((monthly[idx].mean(axis=0) - monthly_obs) ** 2).mean()) / mean_rate)
            g = np.concatenate([evg[members[i]] for i in idx])
            s.update({f"event_gap_{k}": v for k, v in bin_freq(g).items()})
            return s
        rng = np.random.default_rng(20261214)
        full = stat(np.arange(n))
        draws = [stat(rng.integers(0, n, N_EQ)) for _ in range(N_BOOT)]
        for k, v in full.items():
            arr = np.array([dd[k] for dd in draws])
            lo, hi = np.nanpercentile(arr, [5, 95])
            metrics.append(dict(region=region, run=run, metric=k, value=v, band_lo=lo, band_hi=hi, obs=obs[k],
                                obs_in_band=bool(lo <= obs[k] <= hi), half_width=0.5 * (hi - lo)))
        e = occ.mean(axis=0) - occ_obs
        extra = {"event_gap_KS": float(ks_2samp(g_all, og).statistic),
                 "event_duration_KS": float(ks_2samp(ev["duration_hours"], cat["duration_hours"]).statistic),
                 "cell_dry_spell_KS": hist_ks(spells.sum(axis=0), obs_spells),
                 "start_hour_TVD": tvd(hour_dist(sh_all), p_sh_o), "end_hour_TVD": tvd(hour_dist(eh_all), p_eh_o),
                 "gap_residue_TVD": tvd(hour_dist(g_all.astype(int) % 24), p_res_o),
                 "joint_end_next_start_TVD": tvd(joint_dist(pairs), p_joint_o),
                 "joint_end_next_start_TVD_3h": tvd(joint_dist3(pairs), p_joint3_o),
                 "diurnal_ens_bias2": float(e.mean() ** 2), "diurnal_member_var": float(((occ - occ.mean(axis=0)) ** 2).mean()),
                 "gaps_below_13h_share": float((g_all < 13).mean())}
        for k, v in extra.items():
            metrics.append(dict(region=region, run=run, metric=k, value=v))

        src_rows.append(dict(region=region, run=run, **source_diversity(tok, len(cat))))

        if run == "R7":
            nx = tok[tok.event_id > 0]
            gl = nx["trace_phase_gap_level"].astype(str).value_counts(normalize=True)
            rl = tok["trace_phase_row_level"].astype(str).value_counts(normalize=True)
            rl1 = nx["trace_phase_row_level"].astype(str).value_counts(normalize=True)
            off = pd.to_numeric(nx["trace_phase_row_offset_h"], errors="coerce").abs()
            proc_rows.append(dict(region=region, run=run, tokens=len(tok),
                                  **{f"gap_level_{k}": float(v) for k, v in gl.items()},
                                  **{f"row_level_{k}": float(v) for k, v in rl.items()},
                                  **{f"row_level_after_first_{k}": float(v) for k, v in rl1.items()},
                                  row_offset_exact=float((off == 0).mean()), row_offset_le1=float((off <= 1).mean()),
                                  row_offset_le2=float((off <= 2).mean()), row_offset_le3=float((off <= 3).mean()),
                                  row_offset_mean_abs=float(off.mean()),
                                  attr_month_ne_actual=float((tok["trace_attr_period"].astype(str)
                                                              != pd.to_datetime(tok["start_time"]).dt.month.astype(str)).mean())))

met = pd.DataFrame(metrics); met.to_csv(OUT / "r7_metrics.csv", index=False)
pd.DataFrame(bins_rows).to_csv(OUT / "r7_gap_bins.csv", index=False)
src = pd.DataFrame(src_rows); src.to_csv(OUT / "r7_sources.csv", index=False)
if proc_rows:
    pd.DataFrame(proc_rows).to_csv(OUT / "r7_timing_process.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
print(met.pivot_table(index=["region", "metric"], columns="run", values="value").round(4).to_string())
print(src.round(4).to_string(index=False))
if proc_rows:
    print(pd.DataFrame(proc_rows).round(4).T.to_string())

# ── §7 decision (preregistration.md §7.3; thresholds fixed before R7 existed) ──
if "R7" in present:
    dec, detail = [], []
    proc = pd.DataFrame(proc_rows).set_index("region")
    for region in PROJ:
        m = met[met.region == region].set_index(["run", "metric"])
        sv = src.set_index(["region", "run"])

        def v(run, k): return float(m.loc[(run, k), "value"])
        def ob(k): return float(m.loc[("R3", k), "obs"])
        def dl(k): return float(m.loc[("R3", k), "half_width"])
        def err_ok(k): return abs(v("R7", k) - ob(k)) <= abs(v("R3", k) - ob(k)) + dl(k)
        def le(k, tol): return v("R7", k) <= v("R3", k) + tol
        c = {}
        c["1_merges_lt_1"] = v("R7", "merges_per_yr") < 1.0
        c["2_event_bias_half_of_R3"] = abs(v("R7", "events_per_yr") - ob("events_per_yr")) < 0.5 * abs(v("R3", "events_per_yr") - ob("events_per_yr"))
        c["3_gap_KS"] = le("event_gap_KS", 0.02)
        c["4_gap_25_36"] = abs(v("R7", "event_gap_25-36h") - ob("event_gap_25-36h")) <= abs(v("R3", "event_gap_25-36h") - ob("event_gap_25-36h")) + 0.02
        c5 = {"annual_mm": err_ok("annual_mm"), "wet_fraction": err_ok("wet_fraction"),
              "diurnal_rmse": le("diurnal_rmse", dl("diurnal_rmse")),
              "cell_dry_spell_KS": le("cell_dry_spell_KS", 0.02), "event_duration_KS": le("event_duration_KS", 0.02)}
        c["5_other"] = all(c5.values())
        c6 = {"rel_monthly_rmse": le("rel_monthly_rmse", dl("rel_monthly_rmse"))}
        if region == "saudi":
            c6["jjas_mm"] = err_ok("jjas_mm")
        c["6_saudi_dry_season_monthly"] = all(c6.values())
        c["7_start_hour_TVD"] = le("start_hour_TVD", 0.02)
        c["8_end_hour_TVD"] = le("end_hour_TVD", 0.02)
        c["9_gap_residue_TVD"] = le("gap_residue_TVD", 0.02)
        c["10_joint_3h_TVD"] = le("joint_end_next_start_TVD_3h", 0.02)
        c["11_diurnal_shape_mse"] = le("diurnal_shape_mse", dl("diurnal_shape_mse"))
        s3, s7 = sv.loc[(region, "R3")], sv.loc[(region, "R7")]
        c12 = {"effective": s7.effective_sources >= 0.85 * s3.effective_sources,
               "top1_use": s7.top1pct_use_share <= 1.5 * s3.top1pct_use_share,
               "top1_rain": s7.top1pct_rain_share <= 1.5 * s3.top1pct_rain_share}
        c["12_source_diversity"] = all(c12.values())
        fb = sum(float(proc.loc[region].get(f"row_level_after_first_{k}", 0.0) or 0.0) for k in ("month_all", "type_pooled", "global"))
        c["13_row_fallback_le_25pct"] = fb <= 0.25
        dec.append(dict(region=region, **{k: bool(x) for k, x in c.items()}, all_pass=bool(all(c.values()))))
        detail.append(dict(region=region, **{f"5_{k}": bool(x) for k, x in c5.items()}, **{f"6_{k}": bool(x) for k, x in c6.items()},
                           **{f"12_{k}": bool(x) for k, x in c12.items()}, row_fallback_share=fb))
    dd = pd.DataFrame(dec); dd.to_csv(OUT / "r7_decision.csv", index=False)
    pd.DataFrame(detail).to_csv(OUT / "r7_decision_detail.csv", index=False)
    print(dd.T.to_string()); print(pd.DataFrame(detail).T.to_string())
    print("R7 PASSES §7 IN ALL REGIONS" if dd.all_pass.all() else "R7 DOES NOT PASS §7 -> R3 is frozen")

# ── figures ─────────────────────────────────────────────────────────────────
runs_fig = [r for r in ("R3", "R7") if r in present]
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#888888"})
f1, ax = plt.subplots(3, 3, figsize=(11, 8.5), constrained_layout=True)
edges = np.arange(12.5, 72.6, 1.0)
for j, region in enumerate(PROJ):
    for run in ["obs"] + runs_fig:
        g = fig[(region, run)]["gaps"]
        lab = "Observed (catalogue)" if run == "obs" else run
        h, _ = np.histogram(g, bins=edges)
        ax[0, j].step(edges[:-1] + 0.5, h / len(g), where="mid", color=COL[run], ls=LS[run], lw=1.6 if run == "obs" else 1.2, label=lab)
        xs = np.sort(g); ax[1, j].step(xs, np.arange(1, len(xs) + 1) / len(xs), where="post", color=COL[run], ls=LS[run],
                                       lw=1.6 if run == "obs" else 1.2, label=lab)
        ax[2, j].step(np.arange(24), hour_dist(g.astype(int) % 24), where="mid", color=COL[run], ls=LS[run],
                      lw=1.6 if run == "obs" else 1.2, label=lab)
    for x in (24, 48, 72):
        ax[0, j].axvline(x, color="#dddddd", lw=0.6, zorder=0)
    ax[0, j].set_xlim(12, 73); ax[0, j].set_xlabel("Dry gap (h)")
    ax[1, j].set_xscale("log"); ax[1, j].set_xlabel("Dry gap (h, log)")
    ax[2, j].set_xlabel("Gap residue: gap mod 24 (h)")
    ax[0, j].set_title(NAMES[region], fontweight="bold", loc="left")
    for i in range(3):
        ax[i, j].text(-0.1, 1.04, "abcdefghi"[3 * i + j], transform=ax[i, j].transAxes, fontweight="bold", fontsize=10)
ax[0, 0].set_ylabel("Fraction of all gaps per 1 h"); ax[1, 0].set_ylabel("ECDF"); ax[2, 0].set_ylabel("Share of gaps")
ax[0, 0].legend(frameon=False)
f1.suptitle("Internal diagnostic: dry gaps between re-extracted events (Observed, R3, R7)", fontsize=8, x=0.01, ha="left")
f1.savefig(OUT / "fig_r7_gaps.png", dpi=160); f1.savefig(OUT / "fig_r7_gaps.pdf"); plt.close(f1)

cols = ["obs"] + runs_fig
f2, ax = plt.subplots(3, len(cols), figsize=(3.3 * len(cols), 9.0), constrained_layout=True, squeeze=False)
for i, region in enumerate(PROJ):
    js = {r: joint_dist(fig[(region, r)]["pairs"]) for r in cols}
    vmax = max(v.max() for v in js.values())
    for j, r in enumerate(cols):
        a = ax[i, j]
        im = a.imshow(js[r].T, origin="lower", cmap="Blues", vmin=0, vmax=vmax, aspect="equal")
        a.set_xticks(range(0, 24, 6)); a.set_yticks(range(0, 24, 6))
        a.set_xlabel("First dry hour after event (UTC)")
        a.set_ylabel("Next start hour (UTC)" if j == 0 else "")
        t = {"obs": "Observed"}.get(r, r)
        sub = "" if r == "obs" else f"   TVD {tvd(js[r], js['obs']):.3f}"
        a.set_title(f"{NAMES[region]} · {t}{sub}", loc="left", fontweight="bold" if j == 0 else None, fontsize=8)
        a.text(-0.15, 1.04, "abcdefghijkl"[i * len(cols) + j], transform=a.transAxes, fontweight="bold", fontsize=10)
    f2.colorbar(im, ax=ax[i, :].tolist(), shrink=0.8, label="Share of pairs")
f2.suptitle("Internal diagnostic: joint distribution of (first dry hour, next start hour), re-extracted events",
            fontsize=8, x=0.01, ha="left")
f2.savefig(OUT / "fig_r7_joint.png", dpi=160); f2.savefig(OUT / "fig_r7_joint.pdf"); plt.close(f2)

f3, ax = plt.subplots(2, 3, figsize=(11, 5.6), constrained_layout=True)
for j, region in enumerate(PROJ):
    for run in ["obs"] + runs_fig:
        dd = fig[(region, run)]
        lab = "Observed (catalogue)" if run == "obs" else run
        ax[0, j].step(range(24), hour_dist(dd["sh"]), where="mid", color=COL[run], ls=LS[run], lw=1.6 if run == "obs" else 1.2, label=lab)
        ax[1, j].step(range(24), hour_dist(dd["eh"]), where="mid", color=COL[run], ls=LS[run], lw=1.6 if run == "obs" else 1.2, label=lab)
    ax[0, j].set_title(NAMES[region], fontweight="bold", loc="left")
    ax[0, j].set_xlabel("Event start hour (UTC)"); ax[1, j].set_xlabel("First dry hour after event (UTC)")
    for i in range(2):
        ax[i, j].text(-0.1, 1.04, "abcdef"[3 * i + j], transform=ax[i, j].transAxes, fontweight="bold", fontsize=10)
ax[0, 0].set_ylabel("Share of events"); ax[1, 0].set_ylabel("Share of events"); ax[0, 0].legend(frameon=False)
f3.suptitle("Internal diagnostic: start-hour and end-hour marginals, re-extracted events", fontsize=8, x=0.01, ha="left")
f3.savefig(OUT / "fig_r7_hours.png", dpi=160); f3.savefig(OUT / "fig_r7_hours.pdf"); plt.close(f3)
print("done")
