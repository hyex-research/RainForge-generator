"""Tests for rainforge_core.evaluation module."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from rainforge_core.evaluation import (
    EvaluationReport,
    build_evaluation_report,
    compute_distribution_metrics,
    compute_event_metrics,
    compute_spatial_metrics,
)
from rainforge_core.evaluation.helpers import (
    domain_spell_lengths,
    histogram_data,
    monthly_mean,
    spell_lengths,
    wet_fraction,
    acf_domain_mean,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_cube(
    nt: int = 200,
    ny: int = 4,
    nx: int = 5,
    wet_frac: float = 0.3,
    intensity: float = 3.0,
    seed: int = 42,
    start: str = "2020-01-01",
) -> xr.DataArray:
    """Create a synthetic precipitation cube with controlled wet fraction."""
    rng = np.random.default_rng(seed)
    times = np.arange(nt, dtype="timedelta64[1h]") + np.datetime64(start)
    data = np.zeros((nt, ny, nx), dtype="float32")
    mask = rng.random((nt, ny, nx)) < wet_frac
    data[mask] = rng.exponential(intensity, size=mask.sum()).astype("float32")
    return xr.DataArray(
        data,
        dims=["time", "y", "x"],
        coords={
            "time": times,
            "y": np.linspace(17.0, 18.0, ny),
            "x": np.linspace(42.0, 43.0, nx),
        },
        name="precip",
    )


def _make_event_catalog(n: int = 30, seed: int = 11) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "event_id": range(n),
        "duration_hours": rng.integers(3, 48, size=n),
        "total_volume": rng.uniform(10, 3000, size=n).round(2),
        "season": rng.choice(["DJF", "MAM", "JJA", "SON"], size=n),
    })


# ---------------------------------------------------------------------------
# Tests: helpers
# ---------------------------------------------------------------------------

class TestHelpers:
    def test_wet_fraction(self):
        da = _make_cube(nt=1000, wet_frac=0.25, seed=1)
        wf = wet_fraction(da, threshold=0.1)
        assert 0.15 < wf < 0.35

    def test_wet_fraction_all_dry(self):
        da = _make_cube(nt=100, wet_frac=0.0)
        assert wet_fraction(da) == 0.0

    def test_spell_lengths_basic(self):
        series = np.array([False, True, True, False, False, False, True, False])
        sp = spell_lengths(series)
        np.testing.assert_array_equal(sp["wet"], [2, 1])
        np.testing.assert_array_equal(sp["dry"], [1, 3, 1])

    def test_spell_lengths_empty(self):
        sp = spell_lengths(np.array([], dtype=bool))
        assert len(sp["wet"]) == 0
        assert len(sp["dry"]) == 0

    def test_domain_spell_lengths(self):
        da = _make_cube(nt=500, wet_frac=0.3)
        sp = domain_spell_lengths(da, threshold=0.0)
        assert len(sp["wet"]) > 0
        assert len(sp["dry"]) > 0

    def test_histogram_data(self):
        vals = np.random.default_rng(0).exponential(2.0, size=1000)
        h = histogram_data(vals, bins=20)
        assert "bin_centers" in h
        assert "values" in h
        assert len(h["bin_centers"]) == 20

    def test_monthly_mean(self):
        da = _make_cube(nt=24 * 60, start="2020-01-01")  # ~60 days
        mm = monthly_mean(da)
        assert mm["months"] == list(range(1, 13))
        assert len(mm["values"]) == 12

    def test_acf_domain_mean(self):
        da = _make_cube(nt=500)
        acf = acf_domain_mean(da, max_lag=24)
        assert len(acf) == 25
        assert acf[0] == 1.0
        # Later lags should be smaller
        assert abs(acf[10]) < abs(acf[0])


# ---------------------------------------------------------------------------
# Tests: compute_distribution_metrics
# ---------------------------------------------------------------------------

class TestDistributionMetrics:
    def test_all_keys_present(self):
        obs = _make_cube(nt=500, seed=1)
        sim = _make_cube(nt=500, seed=2)
        m = compute_distribution_metrics(obs, sim)
        assert "wet_fraction" in m
        assert "hourly_histogram" in m
        assert "dry_spell_histogram" in m
        assert "wet_spell_histogram" in m
        assert "monthly_climatology" in m
        assert "acf_intensity" in m
        assert "acf_occurrence" in m

    def test_wet_fraction_structure(self):
        obs = _make_cube(nt=300, seed=1)
        sim = _make_cube(nt=300, seed=2)
        m = compute_distribution_metrics(obs, sim)
        assert "obs" in m["wet_fraction"]
        assert "sim" in m["wet_fraction"]
        assert 0 <= m["wet_fraction"]["obs"] <= 1

    def test_acf_structure(self):
        obs = _make_cube(nt=300, seed=1)
        sim = _make_cube(nt=300, seed=2)
        m = compute_distribution_metrics(obs, sim, acf_max_lag=24)
        assert len(m["acf_intensity"]["lags"]) == 25
        assert len(m["acf_intensity"]["obs"]) == 25


# ---------------------------------------------------------------------------
# Tests: compute_event_metrics
# ---------------------------------------------------------------------------

class TestEventMetrics:
    def test_all_keys_present(self):
        obs_cat = _make_event_catalog(30, seed=1)
        sim_cat = _make_event_catalog(25, seed=2)
        m = compute_event_metrics(obs_cat, sim_cat)
        assert "duration_histogram" in m
        assert "volume_histogram" in m
        assert "event_count" in m
        assert "duration_summary" in m
        assert "seasonal_fraction" in m

    def test_event_count(self):
        obs_cat = _make_event_catalog(30)
        sim_cat = _make_event_catalog(20)
        m = compute_event_metrics(obs_cat, sim_cat)
        assert m["event_count"]["obs"] == 30
        assert m["event_count"]["sim"] == 20

    def test_summary_fields(self):
        obs_cat = _make_event_catalog(30)
        sim_cat = _make_event_catalog(30)
        m = compute_event_metrics(obs_cat, sim_cat)
        for key in ("mean", "median", "std", "min", "max", "count"):
            assert key in m["duration_summary"]["obs"]


# ---------------------------------------------------------------------------
# Tests: compute_spatial_metrics
# ---------------------------------------------------------------------------

class TestSpatialMetrics:
    def test_field_shapes(self):
        obs = _make_cube(nt=100, ny=4, nx=5)
        sim = _make_cube(nt=100, ny=4, nx=5, seed=99)
        m = compute_spatial_metrics(obs, sim)
        assert len(m["mean_field"]["obs"]) == 4  # ny
        assert len(m["mean_field"]["obs"][0]) == 5  # nx
        assert len(m["variance_field"]["sim"]) == 4

    def test_spatial_corr_structure(self):
        obs = _make_cube(nt=200, ny=4, nx=5)
        sim = _make_cube(nt=200, ny=4, nx=5, seed=99)
        m = compute_spatial_metrics(obs, sim)
        sc = m["spatial_correlation"]
        assert "distance_km" in sc
        assert "obs" in sc
        assert "sim" in sc
        assert len(sc["obs"]) == len(sc["distance_km"])


# ---------------------------------------------------------------------------
# Tests: build_evaluation_report
# ---------------------------------------------------------------------------

class TestBuildReport:
    def test_report_structure(self):
        obs = _make_cube(nt=300, seed=1)
        sim = _make_cube(nt=300, seed=2)
        dist = compute_distribution_metrics(obs, sim, acf_max_lag=12)
        report = build_evaluation_report(distribution=dist)

        assert isinstance(report, EvaluationReport)
        assert "distribution" in report.metrics
        assert "hourly_intensity" in report.charts
        assert "acf_intensity" in report.charts
        assert "acf_occurrence" in report.charts

    def test_chart_types(self):
        obs = _make_cube(nt=300, seed=1)
        sim = _make_cube(nt=300, seed=2)
        dist = compute_distribution_metrics(obs, sim, acf_max_lag=12)
        report = build_evaluation_report(distribution=dist)

        assert report.charts["wet_fraction"]["type"] == "scalar"
        assert report.charts["hourly_intensity"]["type"] == "histogram"
        assert report.charts["monthly_climatology"]["type"] == "bar"
        assert report.charts["acf_intensity"]["type"] == "line"

    def test_save(self, tmp_path):
        obs = _make_cube(nt=200, seed=1)
        sim = _make_cube(nt=200, seed=2)
        dist = compute_distribution_metrics(obs, sim, acf_max_lag=12)
        report = build_evaluation_report(distribution=dist)
        files = report.save(str(tmp_path / "out"))
        assert len(files) > 0
        for f in files:
            assert f.endswith(".json")
