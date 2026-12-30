"""Tests for rainforge_core.states module."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from rainforge_core import ValidationError
from rainforge_core.states import (
    ClusterTypeConfig,
    RuleTypeConfig,
    assign_event_types_cluster,
    assign_event_types_rule_based,
)
from rainforge_core.states.models import BinSpec


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_catalog(n: int = 30) -> pd.DataFrame:
    """Create a minimal synthetic event catalog."""
    rng = np.random.default_rng(99)
    seasons = rng.choice(["DJF", "MAM", "JJA", "SON"], size=n)
    return pd.DataFrame({
        "event_id": range(n),
        "season": seasons,
        "duration_hours": rng.integers(1, 72, size=n),
        "mean_intensity": rng.uniform(0.1, 10.0, size=n).round(3),
        "peak_intensity": rng.uniform(1.0, 40.0, size=n).round(3),
        "total_volume": rng.uniform(5.0, 5000.0, size=n).round(2),
        "wet_area_mean": rng.uniform(0.01, 1.0, size=n).round(3),
        "wet_area_max": rng.uniform(0.1, 1.0, size=n).round(3),
        "month": rng.integers(1, 13, size=n),
    })


# ---------------------------------------------------------------------------
# Tests: rule-based
# ---------------------------------------------------------------------------

class TestRuleBased:
    def test_labels_generated(self):
        df = _make_catalog()
        out = assign_event_types_rule_based(df)
        assert "event_type" in out.columns
        assert len(out) == len(df)
        # Every label should contain the season prefix
        for _, row in out.iterrows():
            assert row["event_type"].startswith(row["season"])

    def test_label_format_without_area(self):
        df = _make_catalog(5)
        out = assign_event_types_rule_based(df)
        # Format: SEASON_intN_durN
        for label in out["event_type"]:
            parts = label.split("_")
            assert len(parts) == 3
            assert parts[1].startswith("int")
            assert parts[2].startswith("dur")

    def test_label_format_with_area(self):
        df = _make_catalog(5)
        config = RuleTypeConfig(area_bins=BinSpec(edges=[0.3, 0.7]))
        out = assign_event_types_rule_based(df, config)
        for label in out["event_type"]:
            parts = label.split("_")
            assert len(parts) == 4
            assert parts[3].startswith("area")

    def test_boundary_values(self):
        """Values exactly on bin edges should fall into the lower bin."""
        df = pd.DataFrame({
            "event_id": [0, 1, 2],
            "season": ["JJA", "JJA", "JJA"],
            "duration_hours": [6, 24, 25],      # edges=[6,24]
            "mean_intensity": [1.0, 5.0, 5.1],  # edges=[1.0,5.0]
        })
        config = RuleTypeConfig(
            intensity_bins=BinSpec(edges=[1.0, 5.0]),
            duration_bins=BinSpec(edges=[6, 24]),
        )
        out = assign_event_types_rule_based(df, config)
        labels = out["event_type"].tolist()
        # value=6 <= edge 6 → dur1;  value=24 <= edge 24 → dur2;  value=25 > 24 → dur3
        assert labels[0].endswith("dur1")
        assert labels[1].endswith("dur2")
        assert labels[2].endswith("dur3")
        # value=1.0 <= edge 1.0 → int1;  value=5.0 <= edge 5.0 → int2;  value=5.1 → int3
        assert "_int1_" in labels[0]
        assert "_int2_" in labels[1]
        assert "_int3_" in labels[2]

    def test_custom_bins(self):
        df = _make_catalog(10)
        config = RuleTypeConfig(
            intensity_bins=BinSpec(edges=[0.5, 2.0, 8.0]),
            duration_bins=BinSpec(edges=[3, 12, 48]),
        )
        out = assign_event_types_rule_based(df, config)
        # Should have int1–int4 and dur1–dur4
        all_labels = out["event_type"].tolist()
        assert all("_int" in l and "_dur" in l for l in all_labels)

    def test_missing_column_raises(self):
        df = pd.DataFrame({"event_id": [0], "season": ["JJA"]})
        with pytest.raises(ValidationError, match="missing required columns"):
            assign_event_types_rule_based(df)

    def test_original_not_mutated(self):
        df = _make_catalog(5)
        original_cols = set(df.columns)
        assign_event_types_rule_based(df)
        assert set(df.columns) == original_cols


# ---------------------------------------------------------------------------
# Tests: kmeans
# ---------------------------------------------------------------------------

class TestCluster:
    def test_labels_generated(self):
        df = _make_catalog(30)
        out, summary = assign_event_types_cluster(df)
        assert "event_type" in out.columns
        assert set(out["event_type"].unique()).issubset(range(6))

    def test_cluster_count(self):
        df = _make_catalog(50)
        config = ClusterTypeConfig(n_clusters=4)
        out, summary = assign_event_types_cluster(df, config)
        assert summary["n_clusters"] == 4
        assert len(summary["clusters"]) == 4

    def test_summary_structure(self):
        df = _make_catalog(30)
        _, summary = assign_event_types_cluster(df)
        assert "features" in summary
        assert "clusters" in summary
        for c in summary["clusters"]:
            assert "cluster_id" in c
            assert "count" in c
            assert "center" in c
            assert isinstance(c["center"], dict)

    def test_cluster_counts_sum(self):
        df = _make_catalog(40)
        out, summary = assign_event_types_cluster(df)
        total = sum(c["count"] for c in summary["clusters"])
        assert total == len(df)

    def test_missing_feature_raises(self):
        df = pd.DataFrame({"event_id": [0], "duration_hours": [5]})
        with pytest.raises(ValidationError, match="missing required feature"):
            assign_event_types_cluster(df)

    def test_small_sample(self):
        """KMeans should handle n_samples == n_clusters gracefully."""
        df = _make_catalog(6)
        config = ClusterTypeConfig(n_clusters=6)
        out, summary = assign_event_types_cluster(df, config)
        assert len(out) == 6

    def test_original_not_mutated(self):
        df = _make_catalog(10)
        original_cols = set(df.columns)
        assign_event_types_cluster(df)
        assert set(df.columns) == original_cols
