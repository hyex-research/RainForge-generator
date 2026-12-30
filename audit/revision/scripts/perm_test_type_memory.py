#!/usr/bin/env python
"""Permutation test of type memory on the pairs R3 uses (preregistration.md §4).

Pairs: truly adjacent events of the 24-year catalogue (one continuous segment),
grouped by the start month of the later (destination) event, cross-month and
cross-year pairs included. Statistic: G = 2 sum_m sum_ij n_mij ln(n_mij n_m /
(n_mi. n_m.j)), the month-stratified G test of independence of C_n and C_n+1.
Null: origin labels permuted within each destination month (both margins of
every month kept), 9999 permutations, seed 20261214.

Writes audit/revision/notes/perm_test_type_memory.csv.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))
import ensemble_eval as EE  # noqa: E402
from rainforge_core.models.config import ModelConfig  # noqa: E402
from rainforge_core.models.fit import _adjacent_pair_index  # noqa: E402

PROJ = {"amazon": "amazon_gap12", "saudi": "saudi_v3", "europe": "europe_v3"}
N_PERM, SEED = 9999, 20261214


def g_stat(src, dst, month, n):
    g, df = 0.0, 0
    for m in np.unique(month):
        s = month == m
        c = np.zeros((n, n))
        np.add.at(c, (src[s], dst[s]), 1)
        r, k, tot = c.sum(1), c.sum(0), c.sum()
        nz = c > 0
        g += 2 * float((c[nz] * np.log(c[nz] * tot / np.outer(r, k)[nz])).sum())
        df += max((r > 0).sum() - 1, 0) * max((k > 0).sum() - 1, 0)
    return g, df


rows = []
rng = np.random.default_rng(SEED)
for region, proj in PROJ.items():
    cat = EE._find_typed_catalog(ROOT / "projects" / proj)
    cat = cat.sort_values("start_time").reset_index(drop=True)
    states = sorted(cat["event_type"].unique().tolist())
    code = cat["event_type"].map({s: i for i, s in enumerate(states)}).to_numpy()
    k = _adjacent_pair_index(cat, ModelConfig(transition_pairs="adjacent"))
    src, dst = code[k], code[k + 1]
    month = cat["month"].to_numpy()[k + 1]                 # destination start month
    n = len(states)
    g_obs, df = g_stat(src, dst, month, n)
    exceed = 0
    perm_src = src.copy()
    g_null = np.empty(N_PERM)
    for b in range(N_PERM):
        for m in np.unique(month):
            idx = np.flatnonzero(month == m)
            perm_src[idx] = src[rng.permutation(idx)]
        g_null[b] = g_stat(perm_src, dst, month, n)[0]
    exceed = int((g_null >= g_obs).sum())
    cross_month = int((cat["month"].to_numpy()[k] != month).sum())
    rows.append(dict(
        region=region, n_pairs=len(k), cross_month_pairs=cross_month, n_types=n,
        G=g_obs, df=df, G_null_mean=float(g_null.mean()), G_null_p95=float(np.percentile(g_null, 95)),
        p_perm=(1 + exceed) / (1 + N_PERM), p_asymptotic=float(stats.chi2.sf(g_obs, df)),
        cond_mutual_info_bits=g_obs / (2 * len(k) * np.log(2)),
        cond_mutual_info_null_mean_bits=float(g_null.mean() / (2 * len(k) * np.log(2))),
        mean_pairs_per_cell=len(k) / (12 * n * n)))
out = ROOT / "audit/revision/notes"
out.mkdir(parents=True, exist_ok=True)
df = pd.DataFrame(rows)
df.to_csv(out / "perm_test_type_memory.csv", index=False)
pd.set_option("display.width", 250)
print(df.round(4).to_string(index=False))
