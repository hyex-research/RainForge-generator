"""Tests for the upper-tail analog rule (retrieval.tail) and the token builder."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from rainforge_core.retrieval import (
    SOURCE_ID_COLUMN, TailConfig, build_tail_pool, build_token, estimate_decluster_hours,
    extremal_index_intervals, is_tail, select_tail_analog, tail_distances,
)
from rainforge_core.retrieval.tail import decluster_runs


def _catalog(n=300, seed=11, gap_hours=None):
    rng = np.random.default_rng(seed)
    dur = rng.integers(3, 120, size=n).astype(float)
    gaps = gap_hours if gap_hours is not None else rng.exponential(120, size=n)
    starts = []
    t = pd.Timestamp("2001-01-01")
    for d, g in zip(dur, gaps):
        starts.append(t)
        t = t + pd.Timedelta(hours=float(d + g))
    starts = pd.to_datetime(starts)
    return pd.DataFrame({
        "event_id": np.arange(n), "start_time": starts,
        "end_time": starts + pd.to_timedelta(dur - 1, unit="h"),
        "duration_hours": dur, "month": starts.month,
        "event_type": rng.integers(0, 4, size=n),
        "wet_area_mean": rng.uniform(0.02, 0.6, size=n),
        "wet_area_max": rng.uniform(0.1, 1.0, size=n),
        "peak24_areal": rng.lognormal(1.0, 0.8, size=n),
    })


class TestPool:
    def test_threshold_and_membership(self):
        cat = _catalog()
        pool = build_tail_pool(cat, TailConfig(decluster=False))
        u = float(np.quantile(cat["peak24_areal"], 0.95))
        assert pool.threshold == pytest.approx(u)
        assert (pool.members["peak24_areal"] > u).all()
        assert pool.n_exceedances == int((cat["peak24_areal"] > u).sum())
        assert pool.size == pool.n_exceedances

    def test_explicit_threshold(self):
        cat = _catalog()
        pool = build_tail_pool(cat, TailConfig(threshold=5.0, decluster=False))
        assert pool.threshold == 5.0
        assert pool.size == int((cat["peak24_areal"] > 5.0).sum())

    def test_missing_column_raises(self):
        cat = _catalog().drop(columns=["peak24_areal"])
        with pytest.raises(Exception):
            build_tail_pool(cat, TailConfig())

    def test_decluster_merges_close_pairs_keeps_largest(self):
        cat = _catalog(n=40, gap_hours=np.full(40, 500.0))
        # make events 10 and 11 a cluster: 11 starts 5 h after 10 ends; both large
        cat.loc[11, "start_time"] = cat.loc[10, "end_time"] + pd.Timedelta(hours=5)
        cat.loc[11, "end_time"] = cat.loc[11, "start_time"] + pd.Timedelta(hours=20)
        cat.loc[[10, 11], "peak24_areal"] = [100.0, 150.0]
        cat.loc[5, "peak24_areal"] = 120.0
        pool = build_tail_pool(cat, TailConfig(threshold=50.0, decluster_hours=48.0))
        assert pool.n_exceedances == 3
        assert pool.n_clusters == 2
        ids = set(pool.members["event_id"])
        assert 11 in ids and 5 in ids and 10 not in ids
        assert pool.members.loc[pool.members.event_id == 11, "_cluster_size"].iloc[0] == 2

    def test_decluster_runs_labels(self):
        cat = _catalog(n=6, gap_hours=np.array([10, 10, 300, 10, 300, 10.0]))
        pool_cfg = TailConfig()
        lab = decluster_runs(cat.sort_values("start_time").reset_index(drop=True), 100.0, pool_cfg)
        assert lab["_cluster_id"].tolist() == [0, 0, 0, 1, 1, 2]


class TestExtremalIndex:
    def test_independent_exceedances_near_one(self):
        rng = np.random.default_rng(0)
        T = rng.exponential(500, size=2000) + 1
        th = extremal_index_intervals(T)
        assert th is not None and 0.8 <= th <= 1.0

    def test_clustered_exceedances_below_one(self):
        rng = np.random.default_rng(1)
        # pairs 3 h apart, pairs separated by ~1000 h -> theta ~ 0.5
        T = np.ravel(np.column_stack([np.full(500, 3.0), rng.exponential(1000, 500) + 50]))
        th = extremal_index_intervals(T)
        assert th is not None and th < 0.7

    def test_estimate_returns_clusters(self):
        cat = _catalog(n=60, gap_hours=np.full(60, 400.0))
        tail = cat.sort_values("start_time").reset_index(drop=True)
        run, theta, c = estimate_decluster_hours(tail, TailConfig())
        assert c >= 1 and run >= 0


class TestSelection:
    def test_never_selects_source_and_stays_in_pool(self):
        cat = _catalog()
        pool = build_tail_pool(cat, TailConfig(decluster=False, max_duration_ratio=None))
        ids = set(pool.members["event_id"])
        rng = np.random.default_rng(5)
        for _, m in pool.members.iterrows():
            tok = m.copy()
            tok[SOURCE_ID_COLUMN] = int(m["event_id"])
            sel, info = select_tail_analog(tok, pool, rng, exclude_event_id=int(m["event_id"]))
            assert sel is not None
            assert int(sel["event_id"]) != int(m["event_id"])
            assert int(sel["event_id"]) in ids
            assert info["tail_n_candidates"] <= pool.config.k

    def test_deterministic(self):
        cat = _catalog()
        pool = build_tail_pool(cat, TailConfig())
        tok = pool.members.iloc[3]
        a = select_tail_analog(tok, pool, np.random.default_rng(42), exclude_event_id=int(tok.event_id))
        b = select_tail_analog(tok, pool, np.random.default_rng(42), exclude_event_id=int(tok.event_id))
        assert int(a[0]["event_id"]) == int(b[0]["event_id"])

    def test_pick_frequencies_match_gaussian_weights(self):
        cat = _catalog()
        pool = build_tail_pool(cat, TailConfig(decluster=False, k=10, max_duration_ratio=None,
                                               max_distance=1e9))
        tok = pool.members.iloc[0]
        d = tail_distances(tok, pool)
        order = np.argsort(d, kind="stable")[1:11]          # the 10 nearest others
        dc = d[order]
        h = float(np.median(dc))
        w = np.exp(-dc ** 2 / (2 * h ** 2)); p = w / w.sum()
        assert np.all(np.diff(p) <= 1e-12)                  # weight decreases with distance
        rng = np.random.default_rng(7)
        n = 3000
        picks = [int(select_tail_analog(tok, pool, rng, exclude_event_id=int(tok.event_id))[0]["event_id"])
                 for _ in range(n)]
        ids = pool.members.iloc[order]["event_id"].to_numpy()
        freq = np.array([picks.count(int(i)) / n for i in ids])
        assert set(picks) <= set(int(i) for i in ids)
        assert np.abs(freq - p).max() < 0.03                # binomial sd at n=3000 is ~0.005

    def test_distance_fallback(self):
        cat = _catalog()
        pool = build_tail_pool(cat, TailConfig(decluster=False, max_distance=1e-9, k=4, min_pool=3,
                                               max_duration_ratio=None))
        tok = pool.members.iloc[1]
        sel, info = select_tail_analog(tok, pool, np.random.default_rng(0),
                                       exclude_event_id=int(tok.event_id))
        assert info["tail_fallback"] == 1 and info["tail_n_candidates"] == 4

    def test_self_distance_is_zero_and_month_type_terms(self):
        cat = _catalog()
        pool = build_tail_pool(cat, TailConfig(decluster=False))
        tok = pool.members.iloc[2]
        d = tail_distances(tok, pool)
        assert d[2] == pytest.approx(0.0, abs=1e-12)
        tok2 = tok.copy(); tok2["month"] = (int(tok["month"]) + 6 - 1) % 12 + 1
        assert tail_distances(tok2, pool)[2] == pytest.approx(np.sqrt(1.0 * (6 / 3) ** 2))
        tok3 = tok.copy(); tok3["event_type"] = -1
        assert tail_distances(tok3, pool)[2] == pytest.approx(np.sqrt(0.5))

    def test_only_self_in_pool(self):
        cat = _catalog(n=50)
        cat["peak24_areal"] = 1.0
        cat.loc[7, "peak24_areal"] = 100.0
        pool = build_tail_pool(cat, TailConfig(threshold=50.0))
        sel, info = select_tail_analog(pool.members.iloc[0], pool, np.random.default_rng(0),
                                       exclude_event_id=7)
        assert sel is None and info["reason"] == "only_self_in_pool"


class TestToken:
    def test_is_tail_and_token_fields(self):
        cat = _catalog()
        pool = build_tail_pool(cat, TailConfig(decluster=False))
        row = cat.iloc[0].copy()
        row["source_event_id"] = 0.0
        row["peak24_areal"] = pool.threshold * 2
        tok = build_token(row, cat)
        assert is_tail(tok, pool)
        assert tok[SOURCE_ID_COLUMN] == 0
        row["peak24_areal"] = pool.threshold * 0.5
        assert not is_tail(build_token(row, cat), pool)
        assert not is_tail(build_token(cat.iloc[1].drop("peak24_areal"), cat), pool)


class TestHourAndPeakedness:
    def test_hour_term_and_derived_feature(self):
        cat = _catalog()
        rng = np.random.default_rng(3)
        cat["start_hour"] = rng.integers(0, 24, size=len(cat))
        cat["peak_intensity"] = rng.uniform(5, 50, size=len(cat))
        cat["mean_intensity"] = rng.uniform(0.1, 2, size=len(cat))
        cfg = TailConfig(decluster=False, hour_weight=1.0,
                         structural_features=["duration_hours", "wet_area_mean", "log_peakedness"])
        pool = build_tail_pool(cat, cfg)
        tok = pool.members.iloc[0]
        d = tail_distances(tok, pool)
        assert d[0] == pytest.approx(0.0, abs=1e-12)
        tok2 = tok.copy(); tok2["start_hour"] = (tok["start_hour"] + 12) % 24
        assert tail_distances(tok2, pool)[0] == pytest.approx(np.sqrt(1.0 * (12 / 6) ** 2))
        tok3 = tok.copy(); tok3["start_hour"] = (tok["start_hour"] + 21) % 24   # circular: 3 h
        assert tail_distances(tok3, pool)[0] == pytest.approx(np.sqrt((3 / 6) ** 2))
        # token lacking peak/mean: the derived feature is skipped, not an error
        tok4 = tok.drop(["peak_intensity"])
        assert np.isfinite(tail_distances(tok4, pool)).all()

    def test_token_carries_start_hour(self):
        cat = _catalog()
        row = cat.iloc[0]
        tok = build_token(row, cat)
        assert tok["start_hour"] == float(pd.Timestamp(row["start_time"]).hour)


class TestDurationWindowAndMagnitude:
    def test_duration_window_filters_candidates(self):
        cat = _catalog()
        pool = build_tail_pool(cat, TailConfig(decluster=False, max_duration_ratio=1.5, k=10, min_pool=2))
        rng = np.random.default_rng(0)
        n_ok = n_fb = 0
        for i in range(len(pool.members)):
            tok = pool.members.iloc[i]
            sel, info = select_tail_analog(tok, pool, rng, exclude_event_id=int(tok.event_id))
            if sel is None:
                assert info["reason"] == "too_few_in_duration_window"
                n_fb += 1
            else:
                r = float(sel["duration_hours"]) / float(tok["duration_hours"])
                assert 1 / 1.5 - 1e-9 <= r <= 1.5 + 1e-9
                n_ok += 1
        assert n_ok > 0
        relax = build_tail_pool(cat, TailConfig(decluster=False, max_duration_ratio=1.5, k=10,
                                                min_pool=2, window_fallback="relax"))
        for i in range(len(relax.members)):
            tok = relax.members.iloc[i]
            sel, info = select_tail_analog(tok, relax, rng, exclude_event_id=int(tok.event_id))
            assert sel is not None

    def test_magnitude_term(self):
        cat = _catalog()
        pool = build_tail_pool(cat, TailConfig(decluster=False, magnitude_weight=1.0))
        tok = pool.members.iloc[0]
        d0 = tail_distances(tok, pool)
        assert d0[0] == pytest.approx(0.0, abs=1e-12)
        tok2 = tok.copy(); tok2["peak24_areal"] = tok["peak24_areal"] * 5
        assert tail_distances(tok2, pool)[0] > 0.5
