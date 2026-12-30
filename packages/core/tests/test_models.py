"""Tests for rainforge_core.models — semi-Markov event sequence model."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from rainforge_core import ValidationError
from rainforge_core.models import (
    ModelConfig,
    SemiMarkovModel,
    fit_semi_markov,
    sample_event_sequence,
    validate_model,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_event_seq(n: int = 50, n_types: int = 3, seed: int = 7) -> pd.DataFrame:
    """Create a synthetic event catalog with known structure."""
    rng = np.random.default_rng(seed)
    types = [f"type_{i}" for i in range(n_types)]

    records = []
    cursor = np.datetime64("2020-01-01")
    for eid in range(n):
        gap_h = rng.integers(2, 48)
        cursor = cursor + np.timedelta64(int(gap_h), "h")
        dur_h = rng.integers(3, 30)
        start = cursor
        end = start + np.timedelta64(int(dur_h), "h")
        et = types[rng.integers(0, n_types)]
        month = pd.Timestamp(start).month
        records.append({
            "event_id": eid,
            "event_type": et,
            "start_time": str(start),
            "end_time": str(end),
            "duration_hours": dur_h,
            "month": month,
        })
        cursor = end
    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# Tests: fit_semi_markov
# ---------------------------------------------------------------------------

class TestFitSemiMarkov:
    def test_basic_fit(self):
        df = _make_event_seq()
        model = fit_semi_markov(df)
        assert isinstance(model, SemiMarkovModel)
        assert model.n_states == 3
        assert "all" in model.transition_matrices

    def test_transition_matrix_rows_sum_to_one(self):
        df = _make_event_seq(n=100)
        model = fit_semi_markov(df)
        tm = model.transition_matrices["all"]
        np.testing.assert_allclose(tm.sum(axis=1), 1.0, atol=1e-10)

    def test_transition_matrix_correct_small(self):
        """Verify transitions on a deterministic 4-event sequence."""
        df = pd.DataFrame({
            "event_id": [0, 1, 2, 3],
            "event_type": ["A", "B", "A", "B"],
            "start_time": [
                "2020-01-01 00:00", "2020-01-01 10:00",
                "2020-01-01 20:00", "2020-01-02 06:00",
            ],
            "end_time": [
                "2020-01-01 05:00", "2020-01-01 15:00",
                "2020-01-02 01:00", "2020-01-02 11:00",
            ],
            "duration_hours": [5, 5, 5, 5],
        })
        model = fit_semi_markov(df)
        # Transitions: A->B, B->A, A->B
        # A->B = 2/2 = 1.0,  A->A = 0
        # B->A = 1/1 = 1.0,  B->B = 0
        tm = model.transition_matrices["all"]
        idx_a = model.state_index("A")
        idx_b = model.state_index("B")
        assert tm[idx_a, idx_b] == 1.0
        assert tm[idx_b, idx_a] == 1.0

    def test_monthly_conditioning(self):
        df = _make_event_seq(n=100)
        config = ModelConfig(condition_on="month")
        model = fit_semi_markov(df, config)
        # Should have per-month matrices plus "all"
        assert "all" in model.transition_matrices
        assert "1" in model.transition_matrices

    def test_global_gap_mode(self):
        df = _make_event_seq()
        config = ModelConfig(gap_mode="global")
        model = fit_semi_markov(df, config)
        assert "__global__" in model.gap_distributions

    def test_duration_distributions_populated(self):
        df = _make_event_seq()
        model = fit_semi_markov(df)
        for s in model.states:
            assert len(model.duration_distributions[s].samples) > 0

    def test_missing_column_raises(self):
        df = pd.DataFrame({"event_id": [0], "event_type": ["A"]})
        with pytest.raises(ValidationError, match="missing required columns"):
            fit_semi_markov(df)

    def test_too_few_events_raises(self):
        df = pd.DataFrame({
            "event_id": [0],
            "event_type": ["A"],
            "start_time": ["2020-01-01"],
            "end_time": ["2020-01-02"],
            "duration_hours": [24],
        })
        with pytest.raises(ValidationError, match="at least"):
            fit_semi_markov(df)


# ---------------------------------------------------------------------------
# Tests: sample_event_sequence
# ---------------------------------------------------------------------------

class TestSampleEventSequence:
    def test_basic_sampling(self):
        df = _make_event_seq()
        model = fit_semi_markov(df)
        result = sample_event_sequence(
            model, "2021-01-01", "2021-12-31", seed=42,
        )
        assert len(result) > 0
        assert set(result.columns) >= {
            "event_id", "event_type", "start_time", "end_time",
            "duration_hours", "gap_before_hours",
        }

    def test_time_monotonically_increasing(self):
        df = _make_event_seq(n=80)
        model = fit_semi_markov(df)
        result = sample_event_sequence(model, "2021-06-01", "2021-12-01", seed=0)
        starts = pd.to_datetime(result["start_time"])
        assert starts.is_monotonic_increasing

    def test_covers_target_period(self):
        df = _make_event_seq(n=80)
        model = fit_semi_markov(df)
        result = sample_event_sequence(model, "2021-01-01", "2021-06-01", seed=1)
        if len(result) > 0:
            first = pd.Timestamp(result["start_time"].iloc[0])
            last = pd.Timestamp(result["end_time"].iloc[-1])
            assert first >= pd.Timestamp("2021-01-01")
            # Last event should reach near end
            assert last >= pd.Timestamp("2021-04-01")  # at least halfway

    def test_reproducibility(self):
        df = _make_event_seq()
        model = fit_semi_markov(df)
        r1 = sample_event_sequence(model, "2021-01-01", "2021-06-01", seed=99)
        r2 = sample_event_sequence(model, "2021-01-01", "2021-06-01", seed=99)
        pd.testing.assert_frame_equal(r1, r2)

    def test_different_seeds_differ(self):
        df = _make_event_seq()
        model = fit_semi_markov(df)
        r1 = sample_event_sequence(model, "2021-01-01", "2021-06-01", seed=1)
        r2 = sample_event_sequence(model, "2021-01-01", "2021-06-01", seed=2)
        assert not r1["event_type"].equals(r2["event_type"])

    def test_sampled_types_are_valid(self):
        df = _make_event_seq()
        model = fit_semi_markov(df)
        result = sample_event_sequence(model, "2021-01-01", "2021-12-31", seed=5)
        assert set(result["event_type"]).issubset(set(model.states))


# ---------------------------------------------------------------------------
# Tests: seasonal (period) conditioning
# ---------------------------------------------------------------------------

def _seasonal_catalog(seed: int = 0) -> pd.DataFrame:
    """3 years of events with a strong seasonal cycle: JJA frequent+intense,
    DJF sparse+weak, shoulder seasons in between."""
    rng = np.random.default_rng(seed)
    rows = []
    eid = 0
    cursor = pd.Timestamp("2010-01-01")
    end = pd.Timestamp("2013-01-01")
    seas = {12: "DJF", 1: "DJF", 2: "DJF", 3: "MAM", 4: "MAM", 5: "MAM",
            6: "JJA", 7: "JJA", 8: "JJA", 9: "SON", 10: "SON", 11: "SON"}
    while cursor < end:
        m = cursor.month
        if m in (6, 7, 8):       # summer: short gaps, long intense events
            gap, dur, inten = rng.integers(3, 12), rng.integers(6, 24), rng.uniform(3, 8)
        elif m in (12, 1, 2):    # winter: long gaps, short weak events
            gap, dur, inten = rng.integers(60, 140), rng.integers(2, 6), rng.uniform(0.2, 1.0)
        else:                    # shoulder
            gap, dur, inten = rng.integers(20, 50), rng.integers(3, 10), rng.uniform(1, 3)
        cursor = cursor + pd.Timedelta(hours=int(gap))
        if cursor >= end:
            break
        start = cursor
        e = start + pd.Timedelta(hours=int(dur))
        rows.append({
            "event_id": eid, "event_type": f"type_{eid % 3}",
            "start_time": str(start), "end_time": str(e),
            "duration_hours": int(dur), "month": start.month,
            "season": seas[start.month], "start_hour": start.hour,
            "mean_intensity": float(inten), "total_volume": float(inten * dur),
        })
        cursor = e
        eid += 1
    return pd.DataFrame(rows)


def _clustered_catalog(seed: int = 0, n_clusters: int = 140) -> pd.DataFrame:
    """Events arriving in clusters: active spells of several short-gap events,
    separated by long quiescent gaps. No seasonality."""
    rng = np.random.default_rng(seed)
    rows = []
    eid = 0
    cursor = pd.Timestamp("2010-01-01")
    seas = {12: "DJF", 1: "DJF", 2: "DJF", 3: "MAM", 4: "MAM", 5: "MAM",
            6: "JJA", 7: "JJA", 8: "JJA", 9: "SON", 10: "SON", 11: "SON"}
    for _ in range(n_clusters):
        k = int(rng.integers(3, 9))                 # events in the active spell
        for _ in range(k):
            cursor = cursor + pd.Timedelta(hours=int(rng.integers(1, 6)))  # short gap
            dur = int(rng.integers(2, 8))
            start = cursor
            e = start + pd.Timedelta(hours=dur)
            rows.append({
                "event_id": eid, "event_type": f"type_{eid % 2}",
                "start_time": str(start), "end_time": str(e),
                "duration_hours": dur, "month": start.month,
                "season": seas[start.month], "start_hour": start.hour,
                "mean_intensity": float(rng.uniform(1, 4)), "total_volume": float(dur * 2),
            })
            cursor = e
            eid += 1
        cursor = cursor + pd.Timedelta(hours=int(rng.integers(150, 400)))   # quiescent gap
    return pd.DataFrame(rows)


class TestSeasonalConditioning:
    def test_fit_season_populates_period_keys(self):
        model = fit_semi_markov(_seasonal_catalog(), ModelConfig(condition_on="season"))
        assert set(model.initial_probs_by_period) <= {"DJF", "MAM", "JJA", "SON"}
        assert "JJA" in model.transition_matrices and "all" in model.transition_matrices
        assert "JJA" in model.gap_distributions            # period-keyed gaps
        assert any(k.startswith("JJA|") for k in model.intensity_distributions)
        assert any(k.startswith("JJA|") for k in model.duration_distributions)

    def test_month_conditioning_still_works(self):
        model = fit_semi_markov(_seasonal_catalog(), ModelConfig(condition_on="month"))
        assert "all" in model.transition_matrices
        assert any(k in model.transition_matrices for k in ["6", "7", "8"])

    def test_none_leaves_period_dicts_empty(self):
        model = fit_semi_markov(_seasonal_catalog(), ModelConfig(condition_on=None))
        assert model.initial_probs_by_period == {}

    def test_seasonal_sampling_reproduces_cycle(self):
        """Summer months should sample more, intenser events than winter."""
        model = fit_semi_markov(_seasonal_catalog(), ModelConfig(condition_on="season"))
        seq = sample_event_sequence(model, "2025-01-01", "2025-12-31", seed=3)
        seq["m"] = pd.to_datetime(seq["start_time"]).dt.month
        jja = seq[seq["m"].isin([6, 7, 8])]
        djf = seq[seq["m"].isin([12, 1, 2])]
        assert len(jja) > len(djf)                          # arrival-rate cycle
        assert jja["mean_intensity"].mean() > 2 * djf["mean_intensity"].mean()

    def test_seasonal_save_load_roundtrip(self, tmp_path):
        model = fit_semi_markov(_seasonal_catalog(), ModelConfig(condition_on="season"))
        path = str(tmp_path / "m.json")
        model.save(path)
        loaded = SemiMarkovModel.load(path)
        assert set(loaded.initial_probs_by_period) == set(model.initial_probs_by_period)
        for p in model.initial_probs_by_period:
            np.testing.assert_allclose(
                loaded.initial_probs_by_period[p], model.initial_probs_by_period[p])
        r1 = sample_event_sequence(model, "2025-01-01", "2025-06-01", seed=8)
        r2 = sample_event_sequence(loaded, "2025-01-01", "2025-06-01", seed=8)
        pd.testing.assert_frame_equal(r1, r2)


class TestEventAttrCoupling:
    def test_fit_builds_joint_tables(self):
        model = fit_semi_markov(
            _seasonal_catalog(), ModelConfig(condition_on="month", couple_event_attrs=True))
        # core attrs + any present extent features (total_volume here)
        assert model.event_attr_columns[:3] == ["start_hour", "duration_hours", "mean_intensity"]
        assert "total_volume" in model.event_attr_columns
        assert "__global__" in model.event_attr_samples
        assert model.event_attr_samples["__global__"].shape[1] == len(model.event_attr_columns)

    def test_coupled_extra_features_emitted(self):
        """Volume/peak/area co-sampled values are emitted into the sequence so
        the retrieval token uses real values, not type medians."""
        model = fit_semi_markov(
            _seasonal_catalog(), ModelConfig(condition_on="month", couple_event_attrs=True))
        seq = sample_event_sequence(model, "2025-01-01", "2025-06-01", seed=1)
        assert "total_volume" in seq.columns
        assert seq["total_volume"].notna().all()

    def test_coupling_off_by_default(self):
        model = fit_semi_markov(_seasonal_catalog(), ModelConfig(condition_on="month"))
        assert model.event_attr_samples == {}

    def test_coupling_preserves_onset_duration_correlation(self):
        """If short events start in the afternoon and long events at night,
        coupled sampling must reproduce that correlation (independent marginals
        would not)."""
        rng = np.random.default_rng(0)
        rows = []
        cursor = pd.Timestamp("2010-06-01")
        for eid in range(300):
            afternoon = eid % 2 == 0
            hour = int(rng.integers(12, 17)) if afternoon else int(rng.integers(0, 5))
            dur = int(rng.integers(1, 4)) if afternoon else int(rng.integers(10, 20))
            start = pd.Timestamp("2010-06-01") + pd.Timedelta(hours=eid * 30 + hour)
            rows.append({
                "event_id": eid, "event_type": "type_0",
                "start_time": str(start),
                "end_time": str(start + pd.Timedelta(hours=dur)),
                "duration_hours": dur, "month": start.month, "season": "JJA",
                "start_hour": start.hour, "mean_intensity": 2.0, "total_volume": float(dur),
            })
        cat = pd.DataFrame(rows)
        model = fit_semi_markov(cat, ModelConfig(condition_on=None, couple_event_attrs=True))
        seq = sample_event_sequence(model, "2025-06-01", "2025-12-31", seed=2)
        h = pd.to_datetime(seq["start_time"]).dt.hour
        afternoon = (h >= 12) & (h <= 17)
        night = h <= 5
        # afternoon onsets should be short, night onsets long
        assert seq.loc[afternoon.values, "duration_hours"].mean() < \
            seq.loc[night.values, "duration_hours"].mean()

    def test_coupling_save_load_roundtrip(self, tmp_path):
        model = fit_semi_markov(
            _seasonal_catalog(), ModelConfig(condition_on="month", couple_event_attrs=True))
        path = str(tmp_path / "m.json")
        model.save(path)
        loaded = SemiMarkovModel.load(path)
        assert loaded.event_attr_columns == model.event_attr_columns
        for k in model.event_attr_samples:
            np.testing.assert_allclose(loaded.event_attr_samples[k], model.event_attr_samples[k])
        r1 = sample_event_sequence(model, "2025-01-01", "2025-06-01", seed=5)
        r2 = sample_event_sequence(loaded, "2025-01-01", "2025-06-01", seed=5)
        pd.testing.assert_frame_equal(r1, r2)


class TestDailyRegime:
    def test_fit_populates_daily_distributions(self):
        model = fit_semi_markov(
            _clustered_catalog(), ModelConfig(condition_on=None, daily_regime=True))
        assert "__global__" in model.wet_run_distributions
        assert "__global__" in model.dry_run_distributions
        assert "__global__" in model.active_gap_distributions
        # dry runs (between clusters) are multi-day; wet runs short
        assert model.dry_run_distributions["__global__"].mean() > \
            model.wet_run_distributions["__global__"].mean()

    def test_off_by_default(self):
        model = fit_semi_markov(_clustered_catalog(), ModelConfig(condition_on=None))
        assert model.wet_run_distributions == {}

    def test_sampling_runs_and_reproducible(self):
        model = fit_semi_markov(
            _clustered_catalog(), ModelConfig(condition_on=None, daily_regime=True))
        r1 = sample_event_sequence(model, "2025-01-01", "2026-12-31", seed=3)
        r2 = sample_event_sequence(model, "2025-01-01", "2026-12-31", seed=3)
        assert len(r1) > 0
        pd.testing.assert_frame_equal(r1, r2)
        # starts remain ordered despite the dry-day jumps
        assert pd.to_datetime(r1["start_time"]).is_monotonic_increasing

    def test_produces_multiday_dry_spells(self):
        """The daily regime must inject multi-day gaps (the dry-run jumps) as
        well as short within-spell gaps."""
        model = fit_semi_markov(
            _clustered_catalog(), ModelConfig(condition_on=None, daily_regime=True))
        seq = sample_event_sequence(model, "2025-01-01", "2027-12-31", seed=5)
        gaps = seq["gap_before_hours"].iloc[1:]
        assert (gaps > 72).any()         # multi-day dry spells present
        assert gaps.median() < 24        # most events cluster within spells

    def test_composes_with_month_conditioning(self):
        model = fit_semi_markov(
            _seasonal_catalog(), ModelConfig(condition_on="month", daily_regime=True,
                                             couple_event_attrs=True))
        seq = sample_event_sequence(model, "2025-01-01", "2025-12-31", seed=2)
        assert len(seq) > 0
        assert pd.to_datetime(seq["start_time"]).is_monotonic_increasing

    def test_save_load_roundtrip(self, tmp_path):
        model = fit_semi_markov(
            _clustered_catalog(), ModelConfig(condition_on=None, daily_regime=True))
        path = str(tmp_path / "m.json")
        model.save(path)
        loaded = SemiMarkovModel.load(path)
        assert set(loaded.wet_run_distributions) == set(model.wet_run_distributions)
        r1 = sample_event_sequence(model, "2025-01-01", "2025-12-31", seed=7)
        r2 = sample_event_sequence(loaded, "2025-01-01", "2025-12-31", seed=7)
        pd.testing.assert_frame_equal(r1, r2)


class TestRegimeSwitching:
    def test_fit_populates_regime(self):
        model = fit_semi_markov(
            _seasonal_catalog(), ModelConfig(condition_on="month", regime_switching=True))
        assert model.regime_initial.size == 2
        assert model.regime_transition.shape == (2, 2)
        np.testing.assert_allclose(model.regime_transition.sum(axis=1), 1.0, atol=1e-9)
        assert any(k.startswith("R") or "|R" in k for k in model.gap_distributions)

    def test_regime_off_by_default(self):
        model = fit_semi_markov(_seasonal_catalog(), ModelConfig(condition_on="month"))
        assert model.regime_initial.size == 0
        assert model.regime_transition.size == 0

    def test_regime_sampling_runs_and_reproducible(self):
        model = fit_semi_markov(
            _seasonal_catalog(), ModelConfig(condition_on="month", regime_switching=True))
        r1 = sample_event_sequence(model, "2025-01-01", "2025-12-31", seed=4)
        r2 = sample_event_sequence(model, "2025-01-01", "2025-12-31", seed=4)
        assert len(r1) > 0
        pd.testing.assert_frame_equal(r1, r2)

    def test_regime_finds_two_gap_modes(self):
        """On clustered data the 2-means split should separate the short
        within-spell gaps from the long quiescent gaps (well-separated centers)."""
        cat = _clustered_catalog(seed=1)
        model = fit_semi_markov(cat, ModelConfig(condition_on=None, regime_switching=True))
        a = model.gap_distributions["R0"].mean()   # active (short)
        q = model.gap_distributions["R1"].mean()    # quiescent (long)
        assert q > 5 * a                            # cleanly separated regimes
        # active regime persists (clusters): P(active|active) is the dominant mass
        assert model.regime_transition[0, 0] > 0.5

    def test_regime_produces_overdispersed_arrivals(self):
        """Regime sampling yields clustered (overdispersed) arrivals."""
        cat = _clustered_catalog(seed=2)
        model = fit_semi_markov(cat, ModelConfig(condition_on=None, regime_switching=True))
        seq = sample_event_sequence(model, "2025-01-01", "2028-12-31", seed=7)
        counts = pd.to_datetime(seq["start_time"]).dt.to_period("W").value_counts()
        assert counts.var() / counts.mean() > 1.0   # overdispersed vs Poisson

    def test_regime_save_load_roundtrip(self, tmp_path):
        model = fit_semi_markov(
            _seasonal_catalog(), ModelConfig(condition_on="month", regime_switching=True))
        path = str(tmp_path / "m.json")
        model.save(path)
        loaded = SemiMarkovModel.load(path)
        np.testing.assert_allclose(loaded.regime_transition, model.regime_transition)
        np.testing.assert_allclose(loaded.regime_initial, model.regime_initial)
        r1 = sample_event_sequence(model, "2025-01-01", "2025-06-01", seed=9)
        r2 = sample_event_sequence(loaded, "2025-01-01", "2025-06-01", seed=9)
        pd.testing.assert_frame_equal(r1, r2)


# ---------------------------------------------------------------------------
# Tests: validate_model
# ---------------------------------------------------------------------------

class TestValidateModel:
    def test_basic_validation(self):
        df = _make_event_seq(n=60, seed=1)
        model = fit_semi_markov(df)
        report = validate_model(model, df)
        assert report.n_observed == 60
        assert report.transition_rmse is not None
        # Self-validation RMSE should be 0
        assert report.transition_rmse < 1e-10

    def test_report_to_dict(self):
        df = _make_event_seq()
        model = fit_semi_markov(df)
        report = validate_model(model, df)
        d = report.to_dict()
        assert "n_observed" in d
        assert "gap_mean_observed" in d


# ---------------------------------------------------------------------------
# Tests: save / load
# ---------------------------------------------------------------------------

class TestSaveLoad:
    def test_round_trip(self, tmp_path):
        """Save then load produces an identical model."""
        df = _make_event_seq(n=50)
        original = fit_semi_markov(df)
        path = str(tmp_path / "model.json")

        original.save(path)
        loaded = SemiMarkovModel.load(path)

        assert loaded.states == original.states
        assert loaded.n_states == original.n_states
        assert loaded.config.gap_mode == original.config.gap_mode
        assert loaded.config.condition_on == original.config.condition_on
        np.testing.assert_allclose(loaded.initial_probs, original.initial_probs)

        for key in original.transition_matrices:
            np.testing.assert_allclose(
                loaded.transition_matrices[key],
                original.transition_matrices[key],
            )

        for state in original.states:
            np.testing.assert_array_equal(
                loaded.duration_distributions[state].samples,
                original.duration_distributions[state].samples,
            )

    def test_loaded_model_can_sample(self, tmp_path):
        """A loaded model produces valid samples."""
        df = _make_event_seq(n=50)
        model = fit_semi_markov(df)
        path = str(tmp_path / "model.json")
        model.save(path)

        loaded = SemiMarkovModel.load(path)
        result = sample_event_sequence(loaded, "2025-01-01", "2025-06-01", seed=42)
        assert len(result) > 0
        assert set(result["event_type"]).issubset(set(loaded.states))

    def test_round_trip_reproducible(self, tmp_path):
        """Same seed on original and loaded model produce identical samples."""
        df = _make_event_seq(n=50)
        model = fit_semi_markov(df)
        path = str(tmp_path / "model.json")
        model.save(path)
        loaded = SemiMarkovModel.load(path)

        r1 = sample_event_sequence(model, "2025-01-01", "2025-06-01", seed=7)
        r2 = sample_event_sequence(loaded, "2025-01-01", "2025-06-01", seed=7)
        pd.testing.assert_frame_equal(r1, r2)
