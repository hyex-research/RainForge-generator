#!/usr/bin/env python
"""Analyse R0-R4 exactly as fixed in audit/revision/preregistration.md.

Inputs : audit/revision/runs/<region>_<run>/{ensemble_metrics.json, members/*}
         audit/rainforge_v1/replay/obs_<region>.npz   observed hourly domain mean / wet cells
         projects/<proj>/states/catalogs/*.parquet    observed typed event catalogue
Outputs: audit/revision/results/
  r0_gate.json            R0 against the saved v5 ensemble_n100 (bit-identity gate)
  metrics_long.csv        every metric: value, 24-member equal-length 5-95 % band, obs, inside
  mechanism.csv           B diagnostics (fallbacks, month keys, merges)
  type_month_freq.csv     C1 monthly type frequencies (obs, R3, R4) and TVD
  type_rain_share.csv     C7 share of rain by type
  decision_R3_R4.csv      the preregistered R4-vs-R3 rule, per region and metric
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))
import ensemble_eval as EE  # noqa: E402
from rainforge_core.evaluation.ensemble import _band  # noqa: E402

RUNS = ["R0", "R1", "R2", "R3", "R4"]
PROJ = {"amazon": "amazon_gap12", "saudi": "saudi_v3", "europe": "europe_v3"}
RUNDIR = ROOT / "audit/revision/runs_fast"     # generation-only pass (same members as runs/)
OFFICIAL = ROOT / "audit/revision/runs"        # full ensemble_eval runs (metrics step)
OUT = ROOT / "audit/revision/results"
OUT.mkdir(parents=True, exist_ok=True)
TAU, NCELL, HOURS_PER_YEAR = 0.1, 900, 8766.0
SIM_T = np.arange(np.datetime64("2020-01-01T00"), np.datetime64("2021-01-01T00"), np.timedelta64(1, "h"))
SIM_HOUR = (SIM_T.astype("int64") % 24).astype(int)
SIM_MONTH = SIM_T.astype("datetime64[M]").astype(int) % 12 + 1
RNG = np.random.default_rng(20261214)
N_BOOT, N_EQ = 1000, 24


def tf(v):
    """trace columns are stored as strings when they mix None and bool."""
    return v in (True, "True")


# ── observations ──────────────────────────────────────────────────────────────
def obs_bundle(region):
    o = np.load(ROOT / f"audit/rainforge_v1/replay/obs_{region}.npz")
    t = o["time"].astype("datetime64[h]")
    dm = o["dm"]
    hour = (t.astype("int64") % 24).astype(int)
    month = t.astype("datetime64[M]").astype(int) % 12 + 1
    cat = EE._find_typed_catalog(ROOT / "projects" / PROJ[region]).sort_values("start_time").reset_index(drop=True)
    occ = np.array([(dm[hour == h] > TAU).mean() for h in range(24)])
    monthly = np.array([dm[month == m].mean() for m in range(1, 13)])
    jjas = month >= 6
    jjas &= month <= 9
    years = t.astype("datetime64[Y]").astype(int) + 1970
    roll = {w: np.convolve(dm, np.ones(w), "valid") for w in (72, 168)}
    return dict(dm=dm, occ=occ, monthly=monthly, mean_rate=dm.mean(),
                wet=o["n_wet"].sum() / o["n_valid"].sum(),
                jjas=float(np.mean([dm[jjas & (years == y)].sum() for y in np.unique(years)])),
                events=len(cat) / 24.0, cat=cat, roll=roll)


# ── one run ───────────────────────────────────────────────────────────────────
def run_bundle(region, run):
    d = RUNDIR / f"{region}_{run}" / "members"
    h = np.load(d / "hourly.npz")
    tok = pd.read_parquet(d / "tokens.parquet")
    ev = pd.read_parquet(d / "events.parquet")
    members = h["members"]
    return dict(members=members, dm=h["dm"], n_wet=h["n_wet"], tok=tok, ev=ev)


def per_member(rb, ob, region):
    """Per-member values of the A metrics (index = position in rb['members'])."""
    dm, n_wet = rb["dm"], rb["n_wet"]
    m = len(rb["members"])
    occ = np.array([[(dm[k][SIM_HOUR == hh] > TAU).mean() for hh in range(24)] for k in range(m)])
    monthly = np.array([[dm[k][SIM_MONTH == mo].mean() for mo in range(1, 13)] for k in range(m)])
    ev_n = rb["ev"].groupby("member").size().reindex(rb["members"], fill_value=0).to_numpy()
    return dict(
        annual=dm.mean(axis=1) * HOURS_PER_YEAR,
        wet=n_wet.sum(axis=1) / (dm.shape[1] * NCELL),
        diurnal_rmse=np.sqrt(((occ - ob["occ"]) ** 2).mean(axis=1)),
        occ=occ, monthly=monthly, events=ev_n.astype(float),
        jjas=dm[:, (SIM_MONTH >= 6) & (SIM_MONTH <= 9)].sum(axis=1))


def pair_stats(ev_or_tok, value_col, by="member"):
    """Adjacent pairs within each member (sim) or within the record (obs)."""
    out = []
    for _, g in (ev_or_tok.groupby(by) if by else [(0, ev_or_tok)]):
        v = g[value_col].to_numpy()
        out.append((v[:-1], v[1:]))
    return out


def c_stats_from_pairs(type_pairs, vol_pairs, dur_pairs, heavy_u):
    a = np.concatenate([p[0] for p in type_pairs]); b = np.concatenate([p[1] for p in type_pairs])
    va = np.concatenate([p[0] for p in vol_pairs]); vb = np.concatenate([p[1] for p in vol_pairs])
    da = np.concatenate([p[0] for p in dur_pairs]); db = np.concatenate([p[1] for p in dur_pairs])
    ha, hb = va > heavy_u, vb > heavy_u
    return {"C2_same_type": float((a == b).mean()),
            "C3_rain_spearman": float(spearmanr(va, vb)[0]),
            "C4_duration_spearman": float(spearmanr(da, db)[0]),
            "C5_heavy_after_heavy": float(hb[ha].mean()) if ha.any() else np.nan}


def analyse():
    rows, mech, tvd_rows, share_rows = [], [], [], []
    gate = {}
    obs_cache = {}
    for region, proj in PROJ.items():
        ob = obs_cache[region] = obs_bundle(region)
        cat = ob["cat"]
        heavy_u = float(np.percentile(cat["total_volume"], 90))
        o_type = c_stats_from_pairs(pair_stats(cat, "event_type", None), pair_stats(cat, "total_volume", None),
                                    pair_stats(cat, "duration_hours", None), heavy_u)
        obs_vals = {"A1_annual_mm": ob["mean_rate"] * HOURS_PER_YEAR, "A2_rel_monthly_rmse": 0.0,
                    "A3_wet_fraction": ob["wet"], "A4_diurnal_rmse": 0.0, "A5_events_per_yr": ob["events"],
                    "A6_jjas_mm": ob["jjas"], **o_type,
                    **{f"C6_{w}h_p{q}": float(np.percentile(ob["roll"][w], q)) for w in (72, 168) for q in (95, 99)}}
        obs_types = cat.groupby(["month", "event_type"]).size().unstack(fill_value=0)
        obs_share = cat.groupby("event_type")["total_volume"].sum() / cat["total_volume"].sum()

        for run in RUNS:
            rb = run_bundle(region, run)
            pm = per_member(rb, ob, region)
            n = len(rb["members"])
            boot = RNG.integers(0, n, size=(N_BOOT, N_EQ))
            tok, ev = rb["tok"], rb["ev"]
            mpos = {m: i for i, m in enumerate(rb["members"])}

            # C statistics: pairs per member, pooled over the members of a draw
            tp = {m: p for m, p in zip(sorted(tok.member.unique()), pair_stats(tok, "event_type"))}
            vp = {m: p for m, p in zip(sorted(ev.member.unique()), pair_stats(ev, "total_volume"))}
            dp = {m: p for m, p in zip(sorted(ev.member.unique()), pair_stats(ev, "duration_hours"))}
            roll = {w: np.array([np.convolve(rb["dm"][k], np.ones(w), "valid") for k in range(n)]) for w in (72, 168)}

            def stat_set(idx):
                mem = [rb["members"][i] for i in idx]
                rel = lambda c: np.sqrt(((c - ob["monthly"]) ** 2).mean()) / ob["mean_rate"]  # noqa: E731
                s = {"A1_annual_mm": pm["annual"][idx].mean(),
                     "A2_rel_monthly_rmse": rel(pm["monthly"][idx].mean(axis=0)),
                     "A3_wet_fraction": pm["wet"][idx].mean(),
                     "A4_diurnal_rmse": pm["diurnal_rmse"][idx].mean(),
                     "A5_events_per_yr": pm["events"][idx].mean(),
                     "A6_jjas_mm": pm["jjas"][idx].mean()}
                s.update(c_stats_from_pairs([tp[m] for m in mem if m in tp], [vp[m] for m in mem if m in vp],
                                            [dp[m] for m in mem if m in dp], heavy_u))
                for w in (72, 168):
                    pool = roll[w][idx].ravel()
                    for q in (95, 99):
                        s[f"C6_{w}h_p{q}"] = float(np.percentile(pool, q))
                return s

            full = stat_set(np.arange(n))
            draws = [stat_set(b) for b in boot]
            for k, v in full.items():
                vals = np.array([d[k] for d in draws])
                lo, hi = np.nanpercentile(vals, [5, 95])
                o = obs_vals[k]
                rows.append(dict(region=region, run=run, metric=k, value=v, band_lo=lo, band_hi=hi, obs=o,
                                 obs_in_band=bool(lo <= o <= hi), bias=v - o,
                                 rel_bias_pct=100 * (v - o) / o if o else np.nan))
            # D1 split of the ensemble-mean diurnal curve
            e = pm["occ"].mean(axis=0) - ob["occ"]
            rows.append(dict(region=region, run=run, metric="A4_ens_bias2", value=float(e.mean() ** 2)))
            rows.append(dict(region=region, run=run, metric="A4_ens_shape", value=float(((e - e.mean()) ** 2).mean())))

            # B: mechanisms (per year = per member)
            src = tok["trace_type_source"].astype(str)
            unseen = ~tok["trace_type_seen_in_final_period"].map(tf)
            attr_seen = tok["trace_type_seen_in_attr_period"].map(lambda v: None if v is None else tf(v))
            final_m = pd.to_datetime(tok["start_time"]).dt.month.astype(str)
            empty = src.str.startswith("empty_row")
            mech.append(dict(
                region=region, run=run, tokens_per_yr=len(tok) / n,
                events_per_yr=len(ev) / n, merges_per_yr=(len(tok) - len(ev)) / n,
                empty_row_draws_per_yr=empty.sum() / n,
                empty_row_rain_mm_per_yr=tok.loc[empty, "areal_depth_mm"].sum() / n,
                empty_row_uniform_per_yr=(src == "empty_row_uniform").sum() / n,
                empty_row_marginal_per_yr=(src == "empty_row_marginal").sum() / n,
                unseen_in_final_month_per_yr=unseen.sum() / n,
                unseen_in_final_month_rain_mm_per_yr=tok.loc[unseen, "areal_depth_mm"].sum() / n,
                unseen_and_empty_row_per_yr=(unseen & empty).sum() / n,
                type_key_ne_final_share=float((tok["trace_type_key_period"].astype(str) != final_m).mean()),
                attr_ne_final_share=float((tok["trace_attr_period"].astype(str) != final_m).mean()),
                tentative_ne_final_share=float((tok["trace_tentative_period"].astype(str) != final_m).mean()),
                attr_pool_fallback_share=float((pd.to_numeric(tok["trace_attr_level"], errors="coerce") > 0).mean()),
                type_unseen_in_attr_month_share=float((attr_seen == False).mean()),  # noqa: E712
            ))

            # C1 and C7
            if run in ("R0", "R3", "R4"):
                st = tok.assign(month=pd.to_datetime(tok["start_time"]).dt.month)
                sim_types = st.groupby(["month", "event_type"]).size().unstack(fill_value=0)
                sim_types.columns = sim_types.columns.astype(str)
                ot = obs_types.copy(); ot.columns = ot.columns.astype(str)
                types = sorted(set(ot.columns) | set(sim_types.columns))
                ot = ot.reindex(columns=types, fill_value=0); stt = sim_types.reindex(index=ot.index, columns=types, fill_value=0)
                for mo in ot.index:
                    p = ot.loc[mo] / ot.loc[mo].sum(); q = stt.loc[mo] / max(stt.loc[mo].sum(), 1)
                    tvd_rows.append(dict(region=region, run=run, month=mo, tvd_vs_obs=0.5 * float(np.abs(p - q).sum()),
                                         obs_events=int(ot.loc[mo].sum()),
                                         **{f"sim_{t}": float(q[t]) for t in types}, **{f"obs_{t}": float(p[t]) for t in types}))
                sh = st.groupby(st["event_type"].astype(str))["areal_depth_mm"].sum() / st["areal_depth_mm"].sum()
                for t in types:
                    share_rows.append(dict(region=region, run=run, event_type=t, sim_share=float(sh.get(t, 0.0)),
                                           obs_share=float(obs_share.get(type(obs_share.index[0])(t), 0.0))))

            if run == "R0":
                gate[region] = r0_gate(region, proj, rb)

    met = pd.DataFrame(rows)
    met.to_csv(OUT / "metrics_long.csv", index=False)
    pd.DataFrame(mech).to_csv(OUT / "mechanism.csv", index=False)
    tvd = pd.DataFrame(tvd_rows)
    # R3 vs R4 monthly TVD
    extra = []
    for region in PROJ:
        a = tvd[(tvd.region == region) & (tvd.run == "R3")].set_index("month")
        b = tvd[(tvd.region == region) & (tvd.run == "R4")].set_index("month")
        cols = [c for c in a.columns if c.startswith("sim_")]
        for mo in a.index:
            extra.append(dict(region=region, month=mo,
                              tvd_R3_vs_R4=0.5 * float(np.abs(a.loc[mo, cols].astype(float) - b.loc[mo, cols].astype(float)).sum())))
    tvd = tvd.merge(pd.DataFrame(extra), on=["region", "month"], how="left")
    tvd.to_csv(OUT / "type_month_freq.csv", index=False)
    pd.DataFrame(share_rows).to_csv(OUT / "type_rain_share.csv", index=False)
    (OUT / "r0_gate.json").write_text(json.dumps(gate, indent=2) + "\n")
    decide(met)


def r0_gate(region, proj, rb):
    """R0 against v5: bands rebuilt from the per-member statistics (as the audit
    replay did) against the saved ensemble_n100, member statistics against the
    replay, and the tokens against the replay."""
    saved = json.loads((ROOT / "projects" / proj / "evaluation/ensemble_n100/ensemble_metrics.json").read_text())
    stats = json.loads((RUNDIR / f"{region}_R0" / "members" / "member_stats.json").read_text())
    rep_stats = json.loads((ROOT / f"audit/rainforge_v1/replay/{region}_full/official.json").read_text())
    out = {}
    refs = {"wet_fraction": saved["distribution"]["wet_fraction"]["sim_band"],
            "monthly_climatology": saved["distribution"]["monthly_climatology"]["sim_band"],
            "diurnal_occurrence": saved["distribution"]["diurnal_occurrence"]["sim_band"],
            "duration_maxima": saved["extremes"]["duration_maxima"]["sim_band"],
            "n_events": saved["event"]["event_count"]["sim_band"]}
    for key, ref in refs.items():
        mine = _band([stats[m][key] for m in sorted(stats, key=int)])
        out[key] = max(float(np.nanmax(np.abs(np.atleast_1d(np.asarray(mine[s], float)) -
                                              np.atleast_1d(np.asarray(ref[s], float))))) for s in ("mean", "lo", "hi"))
    out["member_stats_identical_to_replay"] = bool(all(
        np.array_equal(np.asarray(stats[m][k], float), np.asarray(rep_stats[m][k], float))
        for m in rep_stats for k in rep_stats[m]))
    ntok_saved = saved.get("instantiation", {}).get("transform", {}).get("n_tokens")
    out["n_tokens_saved"], out["n_tokens_R0"] = ntok_saved, int(len(rb["tok"]))
    rep = pd.read_parquet(ROOT / f"audit/rainforge_v1/replay/{region}_full/tokens.parquet")
    out["tokens_identical_to_replay"] = bool(len(rep) == len(rb["tok"]) and
                                             np.array_equal(rep["areal_depth_mm"].to_numpy(), rb["tok"]["areal_depth_mm"].to_numpy()))
    out["pass"] = bool(all(out[k] <= 1e-6 for k in refs) and out["n_tokens_saved"] == out["n_tokens_R0"]
                       and out["tokens_identical_to_replay"] and out["member_stats_identical_to_replay"])
    return out


def decide(met):
    """Preregistered rule: R4 comparable to R3 if no A1-A5 metric is worse by more
    than delta (half the R3 24-member band width) and no C2-C6 statistic moves
    from inside to outside the band (or, both outside, worse by more than delta)."""
    rows = []
    a_metrics = ["A1_annual_mm", "A2_rel_monthly_rmse", "A3_wet_fraction", "A4_diurnal_rmse", "A5_events_per_yr"]
    c_metrics = ["C2_same_type", "C3_rain_spearman", "C4_duration_spearman", "C5_heavy_after_heavy",
                 "C6_72h_p95", "C6_72h_p99", "C6_168h_p95", "C6_168h_p99"]
    for region in PROJ:
        m = met[met.region == region].set_index(["run", "metric"])
        for k in a_metrics + c_metrics:
            r3, r4 = m.loc[("R3", k)], m.loc[("R4", k)]
            delta = 0.5 * (r3.band_hi - r3.band_lo)
            # A2 and A4 are errors (obs = 0): compare the values themselves
            e3, e4 = abs(r3.value - r3.obs), abs(r4.value - r4.obs)
            worse_by_delta = e4 > e3 + delta
            if k in c_metrics:
                if r3.obs_in_band and not r4.obs_in_band:
                    ok = False
                elif not r3.obs_in_band and not r4.obs_in_band:
                    ok = not worse_by_delta
                else:
                    ok = True
            else:
                ok = not worse_by_delta
            rows.append(dict(region=region, metric=k, obs=r3.obs, R3=r3.value, R4=r4.value, delta=delta,
                             R3_obs_in_band=r3.obs_in_band, R4_obs_in_band=r4.obs_in_band, R4_ok=ok))
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "decision_R3_R4.csv", index=False)
    print("R4 comparable to R3 in every region and metric:", bool(d.R4_ok.all()))
    print(d[~d.R4_ok].to_string(index=False) if (~d.R4_ok).any() else "no failing metric")


if __name__ == "__main__":
    analyse()
