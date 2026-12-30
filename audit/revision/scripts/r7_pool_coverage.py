#!/usr/bin/env python
"""R7 design, step 0: offline coverage of the candidate pools (run BEFORE the R7 preregistration).

No model is run. Pools and queries come from the observed catalogue (and, for the gap side,
also from the previous-event end hours seen by the R3 sampler).

Gap side   pool  = observed dry gaps keyed by (month of first dry hour m, hour of first dry hour e)
           query = (m, e) of each observed pair (leave-one-out) and of each R3 token
Row side   pool  = observed events keyed by (start month, type, start hour s)   [= R3 rows + hour]
           query = (m, type, s) of each observed event (leave-one-out)

For each scheme (windows and minimum pool size) it reports at which level the queries are
served and, for the row side, the expected template use: each query spreads one unit of use
uniformly over its pool, which gives the expected share of draws per catalogue event. From
that: distinct sources with non-zero use, effective source count 1/sum(p^2), the use share
and rainfall share of the top 1 % sources. The same quantities are given for the R3 pool
(all rows of the month and type).

Outputs: audit/revision/r7_design/pool_coverage_*.csv and a printed summary.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))
import ensemble_eval as EE  # noqa: E402

PROJ = {"amazon": "amazon_gap12", "saudi": "saudi_v3", "europe": "europe_v3"}
OUT = ROOT / "audit/revision/r7_design"
OUT.mkdir(parents=True, exist_ok=True)


def cdist(a, b):
    d = np.abs(np.asarray(a) - np.asarray(b)) % 24
    return np.minimum(d, 24 - d)


def serve(pool_keys, pool_hours, q_key, q_hour, windows, n_min, exclude=None):
    """Level at which a query is served and the pool indices.
    Levels: 'w<k>' for each window, then 'month_all' (R3 pool, any size >= 1), then 'none'."""
    same = pool_keys == q_key
    if exclude is not None:
        same = same.copy(); same[exclude] = False
    dist = cdist(pool_hours, q_hour)
    for w in windows:
        idx = np.flatnonzero(same & (dist <= w))
        if len(idx) >= n_min:
            return f"w{w}", idx
    idx = np.flatnonzero(same)
    return ("month_all", idx) if len(idx) else ("none", idx)


rows_summary, gap_summary, gap_month_rows = [], [], []
for region, proj in PROJ.items():
    cat = EE._find_typed_catalog(ROOT / "projects" / proj).sort_values("start_time").reset_index(drop=True)
    s = pd.to_datetime(cat["start_time"]); e = pd.to_datetime(cat["end_time"])
    first_dry = e + pd.Timedelta(hours=1)
    gaps = ((s.values[1:] - e.values[:-1]) / np.timedelta64(1, "h") - 1.0)
    g_m = first_dry.dt.month.values[:-1]; g_e = first_dry.dt.hour.values[:-1]
    # R3 queries: previous end (cursor) of every R3 token after the first
    tok = pd.read_parquet(ROOT / f"audit/revision/runs_x1/{region}_R3/members/tokens.parquet").sort_values(["member", "event_id"])
    pe = pd.to_datetime(tok.groupby("member")["end_time"].shift(1))[tok.event_id > 0]
    r3_q = list(zip(pe.dt.month.values, pe.dt.hour.values))

    # ── gap side ────────────────────────────────────────────────────────────
    for windows in [(1, 2, 3), (0, 1, 2, 3), (1, 2, 3, 4, 6), (0, 1, 2, 3, 4, 6)]:
        for n_min in (5, 10, 20):
            for qname, queries in (("obs_LOO", [(g_m[i], g_e[i], i) for i in range(len(gaps))]),
                                   ("R3_tokens", [(m, h, None) for m, h in r3_q])):
                lv = [serve(g_m, g_e, m, h, windows, n_min, exclude=x)[0] for m, h, x in queries]
                vc = pd.Series(lv).value_counts(normalize=True)
                gap_summary.append(dict(region=region, windows=str(windows), n_min=n_min, queries=qname,
                                        **{k: float(vc.get(k, 0.0)) for k in [f"w{w}" for w in windows] + ["month_all", "none"]}))
    # per-month pool sizes (+-3 h) for the R3-token queries
    for m in range(1, 13):
        q = [(mm, h) for mm, h in r3_q if mm == m]
        n_month = int((g_m == m).sum())
        n3 = [int(((g_m == m) & (cdist(g_e, h) <= 3)).sum()) for _, h in q]
        gap_month_rows.append(dict(region=region, month=m, gaps_in_month=n_month, R3_queries=len(q),
                                   median_pool_pm3h=float(np.median(n3)) if n3 else np.nan,
                                   share_pool_pm3h_ge10=float(np.mean(np.array(n3) >= 10)) if n3 else np.nan))

    # ── row side ────────────────────────────────────────────────────────────
    key = (s.dt.month.astype(str) + "|" + cat["event_type"].astype(str)).values
    sh = cat["start_hour"].astype(int).values
    vol = (cat["total_volume"] / 900.0).values
    n = len(cat)

    def usage_stats(use, label, extra):
        p = use / use.sum()
        k = max(1, int(np.ceil(0.01 * n)))
        top = np.argsort(p)[::-1][:k]
        rain_w = p * vol
        return dict(region=region, scheme=label, distinct_sources=int((p > 0).sum()),
                    effective_sources=float(1.0 / np.sum(p ** 2)),
                    top1pct_use_share=float(p[top].sum()), top1pct_rain_share=float(rain_w[top].sum() / rain_w.sum()),
                    **extra)

    # R3 pool: all rows of the month and type
    use = np.zeros(n)
    for i in range(n):
        idx = np.flatnonzero(key == key[i]); use[idx] += 1.0 / len(idx)
    rows_summary.append(usage_stats(use, "R3 (month x type, all hours)", {}))
    for windows in [(0, 1, 2, 3), (1, 2, 3), (0, 1, 2, 3, 4, 6)]:
        for n_min in (3, 5, 10):
            use = np.zeros(n); lv = []; lv_loo = []; off = []
            for i in range(n):
                l, idx = serve(key, sh, key[i], sh[i], windows, n_min)            # expected use (queries incl. self)
                use[idx] += 1.0 / len(idx); lv.append(l)
                l2, idx2 = serve(key, sh, key[i], sh[i], windows, n_min, exclude=i)  # coverage, leave-one-out
                lv_loo.append(l2)
                if len(idx2):
                    off.append(float(np.mean(cdist(sh[idx2], sh[i]))))
            vc = pd.Series(lv_loo).value_counts(normalize=True)
            rows_summary.append(usage_stats(use, f"windows {windows}, n_min {n_min}",
                                            {**{f"LOO_{k}": float(vc.get(k, 0.0)) for k in [f"w{w}" for w in windows] + ["month_all", "none"]},
                                             "LOO_mean_abs_hour_offset": float(np.mean(off))}))

pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
gs = pd.DataFrame(gap_summary); gs.to_csv(OUT / "pool_coverage_gaps.csv", index=False)
gm = pd.DataFrame(gap_month_rows); gm.to_csv(OUT / "pool_coverage_gaps_by_month.csv", index=False)
rs = pd.DataFrame(rows_summary); rs.to_csv(OUT / "pool_coverage_rows.csv", index=False)
print(gs.round(3).to_string(index=False))
print(gm.round(2).to_string(index=False))
print(rs.round(3).to_string(index=False))
