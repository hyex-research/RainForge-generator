"""Tests for rainforge_core.retrieval module."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from rainforge_core import ValidationError
from rainforge_core.retrieval import (
    RetrievalConfig,
    RetrievalIndex,
    build_retrieval_index,
    retrieve_similar_events,
    select_best_match,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_catalog(n: int = 40, seed: int = 55) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    types = rng.choice(["JJA_int1_dur1", "JJA_int1_dur2", "DJF_int1_dur1"], size=n)
    return pd.DataFrame({
        "event_id": range(n),
        "event_type": types,
        "month": rng.integers(1, 13, size=n),
        "duration_hours": rng.integers(3, 50, size=n).astype(float),
        "total_volume": rng.uniform(10, 5000, size=n).round(2),
        "peak_intensity": rng.uniform(1, 40, size=n).round(2),
        "mean_intensity": rng.uniform(0.1, 10, size=n).round(3),
        "wet_area_mean": rng.uniform(0.01, 1.0, size=n).round(3),
    })


def _make_token(**overrides) -> pd.Series:
    base = {
        "event_type": "JJA_int1_dur2",
        "month": 7,
        "duration_hours": 12.0,
        "total_volume": 500.0,
        "peak_intensity": 10.0,
        "mean_intensity": 2.0,
        "wet_area_mean": 0.5,
    }
    base.update(overrides)
    return pd.Series(base)


# ---------------------------------------------------------------------------
# Tests: build_retrieval_index
# ---------------------------------------------------------------------------

class TestBuildIndex:
    def test_basic(self):
        cat = _make_catalog()
        idx = build_retrieval_index(cat)
        assert isinstance(idx, RetrievalIndex)
        assert idx.n_events == 40
        assert idx.feature_matrix.shape == (40, 5)

    def test_custom_features(self):
        cat = _make_catalog()
        cfg = RetrievalConfig(features=["duration_hours", "peak_intensity"])
        idx = build_retrieval_index(cat, cfg)
        assert idx.feature_matrix.shape[1] == 2

    def test_missing_column_raises(self):
        cat = pd.DataFrame({"event_id": [0], "duration_hours": [5]})
        with pytest.raises(ValidationError, match="missing required"):
            build_retrieval_index(cat)

    def test_feature_weights(self):
        cat = _make_catalog()
        cfg = RetrievalConfig(
            feature_weights={"duration_hours": 3.0, "peak_intensity": 1.0}
        )
        idx = build_retrieval_index(cat, cfg)
        # duration_hours weight should be higher than others
        dur_idx = cfg.features.index("duration_hours")
        assert idx.weights[dur_idx] > idx.weights.mean()


# ---------------------------------------------------------------------------
# Tests: retrieve_similar_events
# ---------------------------------------------------------------------------

class TestRetrieve:
    def test_top_k_count(self):
        cat = _make_catalog(40)
        idx = build_retrieval_index(cat, RetrievalConfig(
            match_event_type=False, month_window=None,
        ))
        token = _make_token()
        result = retrieve_similar_events(token, idx, top_k=5)
        assert len(result) == 5
        assert "_distance" in result.columns

    def test_distance_sorted(self):
        cat = _make_catalog(40)
        idx = build_retrieval_index(cat, RetrievalConfig(
            match_event_type=False, month_window=None,
        ))
        token = _make_token()
        result = retrieve_similar_events(token, idx, top_k=10)
        dists = result["_distance"].values
        assert (np.diff(dists) >= -1e-10).all()  # monotonically non-decreasing

    def test_event_type_filter(self):
        cat = _make_catalog(40)
        idx = build_retrieval_index(cat, RetrievalConfig(
            match_event_type=True, month_window=None,
        ))
        token = _make_token(event_type="JJA_int1_dur2")
        result = retrieve_similar_events(token, idx, top_k=40)
        if len(result) > 0:
            assert (result["event_type"] == "JJA_int1_dur2").all()

    def test_month_window_filter(self):
        cat = _make_catalog(100, seed=77)
        idx = build_retrieval_index(cat, RetrievalConfig(
            match_event_type=False, month_window=1,
        ))
        token = _make_token(month=7)
        result = retrieve_similar_events(token, idx, top_k=100)
        if len(result) > 0:
            assert result["month"].isin([6, 7, 8]).all()

    def test_month_window_circular(self):
        """December token with window=1 should match months 11, 12, 1."""
        cat = _make_catalog(100, seed=77)
        idx = build_retrieval_index(cat, RetrievalConfig(
            match_event_type=False, month_window=1,
        ))
        token = _make_token(month=12)
        result = retrieve_similar_events(token, idx, top_k=100)
        if len(result) > 0:
            assert result["month"].isin([11, 12, 1]).all()

    def test_duration_window_filter(self):
        cat = _make_catalog(100, seed=77)
        idx = build_retrieval_index(cat, RetrievalConfig(
            match_event_type=False, month_window=None, duration_window=5.0,
        ))
        token = _make_token(duration_hours=20.0)
        result = retrieve_similar_events(token, idx, top_k=100)
        if len(result) > 0:
            assert (result["duration_hours"] - 20.0).abs().max() <= 5.0

    def test_no_candidates_returns_empty_without_fallback(self):
        cat = _make_catalog(10)
        idx = build_retrieval_index(cat, RetrievalConfig(
            match_event_type=True, month_window=None,
        ))
        token = _make_token(event_type="NONEXISTENT_TYPE")
        result = retrieve_similar_events(token, idx, top_k=5, fallback=False)
        assert len(result) == 0
        assert "_distance" in result.columns

    def test_fallback_always_returns_results(self):
        """With fallback=True, even impossible filters produce results."""
        cat = _make_catalog(20)
        idx = build_retrieval_index(cat, RetrievalConfig(
            match_event_type=True, month_window=0,
        ))
        token = _make_token(event_type="NONEXISTENT_TYPE", month=99)
        result = retrieve_similar_events(token, idx, top_k=5, fallback=True)
        assert len(result) > 0
        assert "_fallback_level" in result.columns
        assert result["_fallback_level"].iloc[0] > 0

    def test_fallback_level_0_when_strict_matches(self):
        """When strict filters find candidates, fallback_level is 0."""
        cat = _make_catalog(40)
        idx = build_retrieval_index(cat, RetrievalConfig(
            match_event_type=False, month_window=None,
        ))
        token = _make_token()
        result = retrieve_similar_events(token, idx, top_k=5)
        assert (result["_fallback_level"] == 0).all()

    def test_top_k_larger_than_candidates(self):
        cat = _make_catalog(5)
        idx = build_retrieval_index(cat, RetrievalConfig(
            match_event_type=False, month_window=None,
        ))
        token = _make_token()
        result = retrieve_similar_events(token, idx, top_k=100)
        assert len(result) == 5


# ---------------------------------------------------------------------------
# Tests: select_best_match
# ---------------------------------------------------------------------------

class TestSelectBestMatch:
    def test_nearest(self):
        cat = _make_catalog(20)
        idx = build_retrieval_index(cat, RetrievalConfig(
            match_event_type=False, month_window=None,
        ))
        token = _make_token()
        cands = retrieve_similar_events(token, idx, top_k=5)
        best = select_best_match(cands, strategy="nearest")
        # Should be the first row (lowest distance)
        assert best["_distance"] == cands["_distance"].iloc[0]

    def test_weighted_random_reproducible(self):
        cat = _make_catalog(30)
        idx = build_retrieval_index(cat, RetrievalConfig(
            match_event_type=False, month_window=None,
        ))
        token = _make_token()
        cands = retrieve_similar_events(token, idx, top_k=10)
        r1 = select_best_match(cands, strategy="weighted_random", seed=42)
        r2 = select_best_match(cands, strategy="weighted_random", seed=42)
        assert r1["event_id"] == r2["event_id"]

    def test_empty_candidates_raises(self):
        empty = pd.DataFrame(columns=["event_id", "_distance"])
        with pytest.raises(ValidationError, match="No candidates"):
            select_best_match(empty)

    def test_invalid_strategy_raises(self):
        cat = _make_catalog(5)
        idx = build_retrieval_index(cat, RetrievalConfig(
            match_event_type=False, month_window=None,
        ))
        cands = retrieve_similar_events(_make_token(), idx, top_k=3)
        with pytest.raises(ValidationError, match="Unknown selection strategy"):
            select_best_match(cands, strategy="magic")
