#!/usr/bin/env python
"""R3/R4 event-dependence statistics at two levels, and what merging does.

token level   : the sampler's events as written (before re-extraction); rain =
                areal depth of the written hours (sum of the domain mean, mm),
                duration = instantiated hours
event level   : events re-extracted from each member with the project's
                extraction settings (as the preregistered C3-C5); rain =
                total_volume / n_cells (mm), duration = duration_hours
observed      : the 24-year catalogue, one continuous record (rain =
                total_volume / n_cells)

Pairs never cross members (each member is an independent synthetic year): the
pairs of a member are (n, n+1) within that member only.

Heavy: rain above u = 90th percentile (numpy linear interpolation) of the
observed catalogue's event rain. P(heavy after heavy) = #{pairs with both
heavy} / #{pairs whose first event is heavy}; the denominators are reported.

Merging: a token is assigned to the re-extracted event that contains its first
written hour above phi (wet fraction > phi); tokens with no such hour belong to
no event. A pair of consecutive tokens is merged when both belong to the same
event.

Writes audit/revision/results/dep_token_vs_event.csv, merge_by_class.csv,
heavy_after_heavy_detail.csv.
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

PROJ = {"amazon": "amazon_gap12", "saudi": "saudi_v3", "europe": "europe_v3"}
RUNS = ["R0", "R3", "R4"]
RUNDIR = ROOT / "audit/revision/runs_fast"
OUT = ROOT / "audit/revision/results"
NCELL = 900


def pair_arrays(df, col, by="member"):
    a, b = [], []
    groups = df.groupby(by) if by else [(0, df)]
    for _, g in groups:
        v = g[col].to_numpy()
        a.append(v[:-1]); b.append(v[1:])
    return np.concatenate(a), np.concatenate(b)


def stats(df, rain, dur, typ, u, by="member", mask_fn=None):
    ra, rb = pair_arrays(df, rain, by)
    da, db = pair_arrays(df, dur, by)
    out = {"n_pairs": len(ra),
           "rain_spearman": float(spearmanr(ra, rb)[0]),
           "duration_spearman": float(spearmanr(da, db)[0])}
    ha, hb = ra > u, rb > u
    out["heavy_first_n"] = int(ha.sum())
    out["heavy_both_n"] = int((ha & hb).sum())
    out["heavy_after_heavy"] = out["heavy_both_n"] / out["heavy_first_n"] if out["heavy_first_n"] else np.nan
    out["heavy_share"] = float((df[rain] > u).mean())
    if typ is not None:
        ta, tb = pair_arrays(df, typ, by)
        out["same_type"] = float((ta == tb).mean())
    return out


def assign_tokens(tok, ev, phi, n_wet_by_member, start="2020-01-01"):
    """Event index (row in ev) of each token, or -1."""
    t0 = np.datetime64(start, "h")
    evt = ev.copy()
    evt["s"] = ((pd.to_datetime(evt.start_time).values.astype("datetime64[h]") - t0) / np.timedelta64(1, "h")).astype(int)
    evt["e"] = ((pd.to_datetime(evt.end_time).values.astype("datetime64[h]") - t0) / np.timedelta64(1, "h")).astype(int)
    owner = np.full(len(tok), -1)
    for m, g in tok.groupby("member"):
        nw = n_wet_by_member[m]
        e = evt[evt.member == m]
        es, ee, eidx = e.s.to_numpy(), e.e.to_numpy(), e.index.to_numpy()
        for i, (s0, h) in zip(g.index, zip(g.start_idx.to_numpy(), g.inst_hours.to_numpy())):
            a, b = max(int(s0), 0), min(int(s0) + int(h), len(nw))
            above = np.flatnonzero(nw[a:b] / NCELL > phi)
            if above.size == 0:
                continue
            hr = a + int(above[0])
            k = np.flatnonzero((es <= hr) & (ee >= hr))
            if k.size:
                owner[tok.index.get_loc(i)] = eidx[k[0]]
    return owner


rows, merge_rows, hah = [], [], []
for region, proj in PROJ.items():
    cat = EE._find_typed_catalog(ROOT / "projects" / proj).sort_values("start_time").reset_index(drop=True)
    cat["rain_mm"] = cat["total_volume"] / NCELL
    u = float(np.percentile(cat["rain_mm"], 90))
    phi = float(json.loads((ROOT / "projects" / proj / "project.json").read_text())["extraction"]["wet_fraction_threshold"])
    o = stats(cat, "rain_mm", "duration_hours", "event_type", u, by=None)
    rows.append(dict(region=region, run="obs", level="catalogue", **o))
    hah.append(dict(region=region, source="observed catalogue", u_mm=u, n_events=len(cat),
                    pairs="consecutive events of the one continuous 2001-2024 record (no break)",
                    **{k: o[k] for k in ("n_pairs", "heavy_first_n", "heavy_both_n", "heavy_after_heavy")}))
    for run in RUNS:
        d = RUNDIR / f"{region}_{run}" / "members"
        tok = pd.read_parquet(d / "tokens.parquet").sort_values(["member", "event_id"]).reset_index(drop=True)
        ev = pd.read_parquet(d / "events.parquet").sort_values(["member", "start_time"]).reset_index(drop=True)
        ev["rain_mm"] = ev["total_volume"] / NCELL
        tok["rain_mm"] = tok["areal_depth_mm"]
        h = np.load(d / "hourly.npz")
        n_wet = {m: h["n_wet"][i] for i, m in enumerate(h["members"])}
        t_stats = stats(tok, "rain_mm", "inst_hours", "event_type", u)
        e_stats = stats(ev, "rain_mm", "duration_hours", None, u)
        rows.append(dict(region=region, run=run, level="token", **t_stats))
        rows.append(dict(region=region, run=run, level="re-extracted event", **e_stats))
        for lvl, st in (("token", t_stats), ("re-extracted event", e_stats)):
            hah.append(dict(region=region, source=f"{run} {lvl}", u_mm=u, n_events=len(tok) if lvl == "token" else len(ev),
                            pairs="within each member only (100 independent years)",
                            **{k: st[k] for k in ("n_pairs", "heavy_first_n", "heavy_both_n", "heavy_after_heavy")}))

        # merging
        tok["owner"] = assign_tokens(tok, ev, phi, n_wet)
        nxt_owner = tok.groupby("member")["owner"].shift(-1)
        has_next = nxt_owner.notna()
        tok["merged_with_next"] = has_next & (tok["owner"] >= 0) & (tok["owner"] == nxt_owner)
        tok["rain_class"] = pd.cut(tok["rain_mm"], [-np.inf, np.percentile(cat["rain_mm"], 50), u, np.inf],
                                   labels=["below obs median", "median-p90", "heavy (>p90)"])
        sub = tok[has_next]
        for cls_col in ("event_type", "rain_class"):
            for cls, g in sub.groupby(cls_col, observed=True):
                merge_rows.append(dict(region=region, run=run, by=cls_col, cls=str(cls), n_pairs=len(g),
                                       p_merge_with_next=float(g["merged_with_next"].mean())))
        merge_rows.append(dict(region=region, run=run, by="all", cls="all", n_pairs=len(sub),
                               p_merge_with_next=float(sub["merged_with_next"].mean())))
        # dependence of token pairs that did / did not merge
        for flag, lab in ((True, "token pairs that merged"), (False, "token pairs that did not merge")):
            a_r, b_r, a_d, b_d = [], [], [], []
            for _, g in tok.groupby("member"):
                f = g["merged_with_next"].to_numpy()[:-1] == flag
                r, dd = g["rain_mm"].to_numpy(), g["inst_hours"].to_numpy()
                a_r.append(r[:-1][f]); b_r.append(r[1:][f]); a_d.append(dd[:-1][f]); b_d.append(dd[1:][f])
            a_r, b_r, a_d, b_d = map(np.concatenate, (a_r, b_r, a_d, b_d))
            ha = a_r > u
            rows.append(dict(region=region, run=run, level=lab, n_pairs=len(a_r),
                             rain_spearman=float(spearmanr(a_r, b_r)[0]), duration_spearman=float(spearmanr(a_d, b_d)[0]),
                             heavy_first_n=int(ha.sum()), heavy_both_n=int((ha & (b_r > u)).sum()),
                             heavy_after_heavy=float(((ha & (b_r > u)).sum()) / ha.sum()) if ha.sum() else np.nan))
        unassigned = float((tok["owner"] < 0).mean())
        merge_rows.append(dict(region=region, run=run, by="tokens without an event (no hour above phi)", cls="all",
                               n_pairs=len(tok), p_merge_with_next=unassigned))

pd.DataFrame(rows).to_csv(OUT / "dep_token_vs_event.csv", index=False)
pd.DataFrame(merge_rows).to_csv(OUT / "merge_by_class.csv", index=False)
pd.DataFrame(hah).to_csv(OUT / "heavy_after_heavy_detail.csv", index=False)
pd.set_option("display.width", 250)
r = pd.DataFrame(rows)
print(r[["region", "run", "level", "n_pairs", "rain_spearman", "duration_spearman", "heavy_first_n", "heavy_after_heavy", "same_type"]]
      .round(3).to_string(index=False))
m = pd.DataFrame(merge_rows)
print(m.round(3).to_string(index=False))
