"""Sequencing options added in the v5 revision (ModelConfig gap_convention,
gap_month, transition_pairs, transition_month, empty_row, sequence_order,
type_sampling). Defaults must reproduce v5; the new options are checked on
small catalogues whose answer is known by hand."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from rainforge_core.events import EventExtractionConfig, extract_events
from rainforge_core.models import (LEGACY_SEQUENCING, ModelConfig, SemiMarkovModel, fit_semi_markov,
                                   sample_event_sequence)
from rainforge_core.models.fit import _adjacent_pair_index, _compute_gaps

H = np.timedelta64(1, "h")


def _cube_with_two_blocks(dry_hours: int) -> xr.DataArray:
    """Two 3-hour wet blocks separated by ``dry_hours`` dry hours."""
    n = 3 + dry_hours + 3 + 6
    times = np.datetime64("2020-06-01T00") + np.arange(n) * H
    data = np.zeros((n, 2, 2), dtype="float32")
    data[0:3] = 1.0
    data[3 + dry_hours:6 + dry_hours] = 1.0
    return xr.DataArray(data, dims=["time", "y", "x"],
                        coords={"time": times, "y": [0.0, 1.0], "x": [0.0, 1.0]}, name="precip")


def _catalog(rows) -> pd.DataFrame:
    """rows: (type, start, duration_h). end_time is the last wet hour, as in the
    extracted catalogue."""
    out = []
    for i, (t, s, d) in enumerate(rows):
        st = pd.Timestamp(s)
        out.append({"event_id": i, "event_type": t, "start_time": st,
                    "end_time": st + pd.Timedelta(hours=d - 1), "duration_hours": float(d),
                    "month": st.month, "start_hour": st.hour, "mean_intensity": 1.0})
    return pd.DataFrame(out)


# ── X2: gap convention, 12 / 13 / 14 dry hours ──────────────────────────────

class TestGapConvention:
    @pytest.mark.parametrize("dry,n_events", [(12, 1), (13, 2), (14, 2)])
    def test_bridging_rule_and_fitted_gap(self, dry, n_events):
        cfg = EventExtractionConfig(threshold=0.1, wet_fraction_threshold=0.0,
                                    min_duration_hours=1, max_gap_hours=12)
        cat = extract_events(_cube_with_two_blocks(dry), config=cfg).to_dataframe()
        assert len(cat) == n_events                      # <= 12 dry hours are bridged
        if n_events == 2:
            cat["month"] = pd.to_datetime(cat["start_time"]).dt.month
            cat["event_type"] = "a"
            legacy = _compute_gaps(cat, ModelConfig(**LEGACY_SEQUENCING)).iloc[0]
            dry_h = _compute_gaps(cat, ModelConfig(gap_convention="dry_hours")).iloc[0]
            assert dry_h == dry                           # the observed dry spell
            assert legacy == dry + 1                      # v5: one hour too long

    def test_hand_example(self):
        # last wet hour 10:00, next wet hour 00:00 the next day -> 13 dry hours
        cat = _catalog([("a", "2020-01-01T08", 3), ("a", "2020-01-02T00", 2)])
        assert _compute_gaps(cat, ModelConfig(gap_convention="dry_hours")).iloc[0] == 13
        assert _compute_gaps(cat, ModelConfig(**LEGACY_SEQUENCING)).iloc[0] == 14
        assert _compute_gaps(cat, ModelConfig()).iloc[0] == 13          # v1.0 default

    @pytest.mark.parametrize("conv,expected", [("dry_hours", 13.0), ("legacy", 14.0)])
    def test_sampler_places_fitted_dry_hours(self, conv, expected):
        # every observed dry spell is 13 h; without onset alignment the sampler
        # must reproduce 13 dry hours under "dry_hours" (14 under legacy)
        rows, t = [], pd.Timestamp("2019-01-01T00")
        for i in range(40):
            rows.append(("a" if i % 2 else "b", t, 3))
            t = t + pd.Timedelta(hours=3 + 13)
        cat = _catalog(rows)
        m = fit_semi_markov(cat, ModelConfig(condition_on="month", condition_start_hour=False,
                                             gap_convention=conv))
        seq = sample_event_sequence(m, "2020-01-01", "2020-01-20", seed=1)
        dry = (seq.start_time.values[1:] - seq.end_time.values[:-1]) / H   # end_time exclusive
        assert np.all(dry == expected)


# ── X10: truly adjacent pairs, origin or destination month ───────────────────

def _pairs_catalog() -> pd.DataFrame:
    return _catalog([
        ("a", "2001-01-10", 5), ("b", "2001-01-30", 5),       # Jan -> Jan
        ("c", "2001-02-02", 5),                               # Jan -> Feb (straddles a month)
        ("a", "2001-12-30", 5),                               # Feb -> Dec (long gap, adjacent)
        ("b", "2002-01-03", 5),                               # Dec -> Jan (straddles a year)
        ("c", "2002-01-20", 5),                               # Jan -> Jan
    ])


class TestAdjacentPairs:
    def test_legacy_counts_pseudo_pair(self):
        m = fit_semi_markov(_pairs_catalog(), ModelConfig(condition_on="month", condition_start_hour=False,
                                                          **LEGACY_SEQUENCING))
        i = {s: k for k, s in enumerate(m.states)}
        jan = m.transition_counts["1"]
        # filtered January subsequence a, b, b, c: b(2001-01-30) -> b(2002-01-03) is not adjacent
        assert jan[i["b"], i["b"]] == 1 and jan.sum() == 3
        assert m.transition_counts["2"].sum() == 0           # the Jan -> Feb pair is counted nowhere

    def test_origin_and_destination_keys(self):
        cat = _pairs_catalog()
        o = fit_semi_markov(cat, ModelConfig(condition_on="month", condition_start_hour=False,
                                             transition_pairs="adjacent", transition_month="origin"))
        d = fit_semi_markov(cat, ModelConfig(condition_on="month", condition_start_hour=False,
                                             transition_pairs="adjacent", transition_month="destination"))
        i = {s: k for k, s in enumerate(o.states)}
        assert o.transition_counts["all"].sum() == 5          # n - 1 adjacent pairs
        # origin month: a->b, b->c, b->c (Jan origins) ; c->a (Feb) ; a->b (Dec)
        assert o.transition_counts["1"][i["b"], i["c"]] == 2 and o.transition_counts["1"].sum() == 3
        assert o.transition_counts["2"][i["c"], i["a"]] == 1
        assert o.transition_counts["12"][i["a"], i["b"]] == 1
        # destination month: b->c (2001-02-02) is a February pair, a->b (2002-01-03) a January pair
        assert d.transition_counts["2"][i["b"], i["c"]] == 1
        assert d.transition_counts["1"][i["a"], i["b"]] == 2
        assert d.transition_counts["12"][i["c"], i["a"]] == 1
        assert d.transition_counts["1"][i["b"], i["b"]] == 0  # no pseudo pair

    def test_hole_and_segment_breaks(self):
        cat = _pairs_catalog()
        cfg = ModelConfig(condition_on="month", condition_start_hour=False,
                          transition_pairs="adjacent", max_fit_gap_hours=24 * 30)
        k = _adjacent_pair_index(cat.sort_values("start_time").reset_index(drop=True), cfg)
        assert list(k) == [0, 1, 3, 4]                         # Feb -> Dec (> 30 days) dropped
        cat2 = cat.assign(segment_id=[0, 0, 0, 1, 1, 1])
        k2 = _adjacent_pair_index(cat2, ModelConfig(transition_pairs="adjacent"))
        assert list(k2) == [0, 1, 3, 4]

    def test_empty_row_marginal(self):
        cat = _pairs_catalog()
        m = fit_semi_markov(cat, ModelConfig(condition_on="month", condition_start_hour=False,
                                             transition_pairs="adjacent", transition_month="destination",
                                             empty_row="month_marginal"))
        i = {s: k for k, s in enumerate(m.states)}
        jan = m.transition_matrices["1"]
        # January destinations: b (from a), b (from a), c (from b) -> marginal b 2/3, c 1/3
        np.testing.assert_allclose(m.type_marginals_by_period["1"], [0, 2 / 3, 1 / 3])
        np.testing.assert_allclose(jan[i["c"]], m.type_marginals_by_period["1"])   # row c is empty
        np.testing.assert_allclose(jan.sum(axis=1), 1.0)

    def test_gap_month_first_dry_hour(self):
        # an event ending 2001-01-31 23:00: legacy keys its gap by the start month
        # (January); first_dry_hour by February
        cat = _catalog([("a", "2001-01-31T20", 4), ("b", "2001-02-03T00", 2), ("a", "2001-02-10", 2)])
        leg = fit_semi_markov(cat, ModelConfig(condition_on="month", condition_start_hour=False,
                                               **LEGACY_SEQUENCING))
        new = fit_semi_markov(cat, ModelConfig(condition_on="month", condition_start_hour=False,
                                               gap_month="first_dry_hour"))
        assert "1" in leg.gap_distributions and "1" not in new.gap_distributions
        assert len(new.gap_distributions["2"].samples) == 2


# ── destination order and month-marginal types ───────────────────────────────

def _seasonal_types_catalog() -> pd.DataFrame:
    """Type 'w' only in Jan-Mar, type 's' only in Jun-Aug, 'x' all year; long gaps."""
    rng = np.random.default_rng(3)
    rows, t = [], pd.Timestamp("2001-01-01T05")
    while t.year < 2011:
        mo = t.month
        pool = ["x"] + (["w", "w"] if mo <= 3 else []) + (["s", "s"] if 6 <= mo <= 8 else [])
        rows.append((pool[rng.integers(len(pool))], t, int(rng.integers(2, 12))))
        t = t + pd.Timedelta(hours=int(rng.integers(30, 24 * 25)))
    return _catalog(rows)


class TestDestinationOrder:
    def _model(self, **kw):
        cfg = ModelConfig(condition_on="month", couple_event_attrs=True, condition_start_hour=True,
                          gap_convention="dry_hours", gap_month="first_dry_hour",
                          transition_pairs="adjacent", transition_month="destination",
                          empty_row="month_marginal", sequence_order="destination", **kw)
        return fit_semi_markov(_seasonal_types_catalog(), cfg)

    def test_types_and_attributes_follow_the_landing_month(self):
        m = self._model()
        for seed in range(5):
            tr = []
            sample_event_sequence(m, "2020-01-01", "2020-12-31T23:00", seed=seed, trace=tr)
            t = pd.DataFrame(tr)
            assert (t.attr_period == t.tentative_period).all()
            assert t.type_seen_in_attr_period.all()            # never a type the month lacked
            assert (t.attr_level == 0).all()                   # never the all-month pool
            assert set(t.type_source.iloc[1:]) <= {"row", "empty_row_marginal"}

    def test_month_marginal_types(self):
        m = self._model(type_sampling="month_marginal")
        tr = []
        seq = sample_event_sequence(m, "2020-01-01", "2020-12-31T23:00", seed=0, trace=tr)
        t = pd.DataFrame(tr)
        assert (t.type_source.iloc[1:] == "marginal").all()
        assert t.type_seen_in_attr_period.all()
        assert len(seq) > 5

    def test_trace_draws_no_random_numbers(self):
        m = self._model()
        a = sample_event_sequence(m, "2020-01-01", "2020-06-30", seed=4)
        b = sample_event_sequence(m, "2020-01-01", "2020-06-30", seed=4, trace=[])
        pd.testing.assert_frame_equal(a, b)

    def test_legacy_defaults_unchanged_by_trace(self):
        m = fit_semi_markov(_seasonal_types_catalog(),
                            ModelConfig(condition_on="month", couple_event_attrs=True, **LEGACY_SEQUENCING))
        a = sample_event_sequence(m, "2020-01-01", "2020-12-31", seed=2)
        tr = []
        b = sample_event_sequence(m, "2020-01-01", "2020-12-31", seed=2, trace=tr)
        pd.testing.assert_frame_equal(a, b)
        assert len(tr) == len(a)

    def test_save_load_roundtrip(self, tmp_path):
        m = self._model()
        p = tmp_path / "model.json"
        m.save(str(p))
        m2 = SemiMarkovModel.load(str(p))
        assert m2.config.sequence_order == "destination" and m2.config.gap_convention == "dry_hours"
        for k in m.transition_counts:
            np.testing.assert_array_equal(m.transition_counts[k], m2.transition_counts[k])
        a = sample_event_sequence(m, "2020-01-01", "2020-12-31", seed=1)
        b = sample_event_sequence(m2, "2020-01-01", "2020-12-31", seed=1)
        pd.testing.assert_frame_equal(a, b)


# ── X1b / X1c: onset alignment that keeps the bridging limit ─────────────────

def _short_gap_catalog() -> pd.DataFrame:
    """Dry spells of 13-23 h (just above the 12 h bridging limit) and onset hours
    spread over the day, so nearest-hour alignment often shortens a gap below 13 h."""
    rng = np.random.default_rng(11)
    rows, t = [], pd.Timestamp("2001-01-01T03")
    while t.year < 2004:
        d = int(rng.integers(2, 6))
        rows.append(("a" if rng.random() < 0.5 else "b", t, d))
        t = t + pd.Timedelta(hours=d + int(rng.integers(13, 24)))
    return _catalog(rows)


class TestSnapRules:
    def _model(self, rule):
        cfg = ModelConfig(condition_on="month", couple_event_attrs=True, condition_start_hour=True,
                          gap_convention="dry_hours", gap_month="first_dry_hour",
                          transition_pairs="adjacent", transition_month="destination",
                          empty_row="month_marginal", sequence_order="destination",
                          snap_rule=rule, snap_min_dry_hours=13.0, snap_redraw_max=10)
        return fit_semi_markov(_short_gap_catalog(), cfg)

    def _dry(self, seq):
        return (seq.start_time.values[1:] - seq.end_time.values[:-1]) / H

    def test_nearest_breaks_the_limit(self):
        seq = sample_event_sequence(self._model("nearest"), "2020-01-01", "2020-06-30", seed=0)
        assert (self._dry(seq) < 13).any()

    @pytest.mark.parametrize("rule", ["min_dry", "redraw"])
    def test_min_dry_rules_keep_the_limit(self, rule):
        m = self._model(rule)
        for seed in range(3):
            tr = []
            seq = sample_event_sequence(m, "2020-01-01", "2020-06-30", seed=seed, trace=tr)
            assert (self._dry(seq) >= 13).all()
            t = pd.DataFrame(tr).iloc[1:]
            assert (t.snap_rule == rule).all()
            # every token still starts at its target hour
            assert (pd.to_datetime(seq.start_time).dt.hour.values[1:] == t.target_hour.values).all()

    def test_redraw_log(self):
        tr = []
        sample_event_sequence(self._model("redraw"), "2020-01-01", "2020-12-31", seed=5, trace=tr)
        t = pd.DataFrame(tr).iloc[1:]
        t = t.astype({"snap_first_rejected": bool, "snap_fallback": bool})
        rej = t[t.snap_first_rejected]
        assert len(rej) > 0
        assert (rej.snap_gap_draws >= 2).all() and (t.loc[~t.snap_first_rejected, "snap_gap_draws"] == 1).all()
        ok = rej[~rej.snap_fallback]
        assert (ok.snap_gap_draws - 1 == ok.snap_month_rejections + ok.snap_dry_rejections + 1).all()
        assert (rej.loc[rej.snap_fallback, "snap_gap_draws"] == 11).all()


# ── R7: phase timing (gap conditioned on the end hour, no alignment) ────────

def _phase_catalog() -> pd.DataFrame:
    """A strict 48-h cycle of 3-h events: type a starts at 03 (first dry hour
    06) and is followed by 14 dry hours; type b then starts at 20 (first dry
    hour 23) and is followed by 28 dry hours, back to 03. The gap is fixed by
    the end hour, and each start hour belongs to one type."""
    rows, t = [], pd.Timestamp("2001-01-01T03")
    while t.year < 2004:
        typ = "a" if t.hour == 3 else "b"
        rows.append((typ, t, 3))
        t = t + pd.Timedelta(hours=3 + (14 if typ == "a" else 28))
    return _catalog(rows)


def _phase_cfg(**kw):
    base = dict(condition_on="month", couple_event_attrs=True, condition_start_hour=True,
                gap_convention="dry_hours", gap_month="first_dry_hour",
                transition_pairs="adjacent", transition_month="destination",
                empty_row="month_marginal", sequence_order="destination", timing="phase")
    base.update(kw)
    return ModelConfig(**base)


class TestPhaseTiming:
    def test_gap_follows_the_end_hour_and_onset_is_not_moved(self):
        m = fit_semi_markov(_phase_catalog(), _phase_cfg())
        for seed in range(3):
            tr = []
            seq = sample_event_sequence(m, "2020-01-01", "2020-06-30", seed=seed, trace=tr)
            t = pd.DataFrame(tr).iloc[1:]
            first_dry_hour = pd.to_datetime(seq.end_time).dt.hour.values[:-1]   # end_time exclusive
            dry = (seq.start_time.values[1:] - seq.end_time.values[:-1]) / H
            # the gap pool is conditioned on the end hour: 06 -> 14 h, 23 -> 28 h
            assert set(first_dry_hour) <= {6, 23}
            assert np.all(dry[first_dry_hour == 6] == 14) and np.all(dry[first_dry_hour == 23] == 28)
            assert set(pd.to_datetime(seq.start_time).dt.hour.values[1:]) <= {3, 20}
            # no alignment: onset = cursor + drawn gap; offset recorded against the actual hour
            assert np.all(dry == t.sampled_gap_h.values)
            s_hour = pd.to_datetime(seq.start_time).dt.hour.values[1:]
            assert np.all((t.phase_row_hour.values - s_hour + 12) % 24 - 12 == t.phase_row_offset_h.values)
            assert set(t.phase_gap_level) <= {"w0", "w1", "w2", "w3", "w4", "w6", "month_all", "global"}

    def test_levels_fall_back_to_the_month_pool(self):
        m = fit_semi_markov(_phase_catalog(), _phase_cfg(phase_min_pool=10 ** 6))
        tr = []
        sample_event_sequence(m, "2020-01-01", "2020-03-31", seed=0, trace=tr)
        t = pd.DataFrame(tr).iloc[1:]
        assert (t.phase_gap_level == "month_all").all() and (t.phase_row_level == "month_all").all()

    def test_exact_level_when_the_pool_is_large(self):
        m = fit_semi_markov(_phase_catalog(), _phase_cfg(phase_min_pool=1))
        tr = []
        sample_event_sequence(m, "2020-01-01", "2020-03-31", seed=0, trace=tr)
        t = pd.DataFrame(tr).iloc[1:]
        assert (t.phase_gap_level == "w0").all() and (t.phase_row_level == "w0").all()
        assert (t.phase_row_offset_h == 0).all()

    def test_align_default_has_no_phase_pool_and_is_unchanged(self):
        cfg = _phase_cfg(timing="align")
        m = fit_semi_markov(_phase_catalog(), cfg)
        assert m.gap_phase_samples == {}
        tr = []
        a = sample_event_sequence(m, "2020-01-01", "2020-06-30", seed=3, trace=tr)
        assert "phase_gap_level" not in pd.DataFrame(tr).columns
        b = sample_event_sequence(m, "2020-01-01", "2020-06-30", seed=3)
        pd.testing.assert_frame_equal(a, b)

    def test_requires_destination_order(self):
        m = fit_semi_markov(_phase_catalog(), _phase_cfg(sequence_order="legacy"))
        with pytest.raises(ValueError):
            sample_event_sequence(m, "2020-01-01", "2020-02-01", seed=0)

    def test_save_load_roundtrip(self, tmp_path):
        m = fit_semi_markov(_phase_catalog(), _phase_cfg(phase_windows_h=(0, 2), phase_min_pool=5))
        p = tmp_path / "model.json"
        m.save(str(p))
        m2 = SemiMarkovModel.load(str(p))
        assert m2.config.timing == "phase" and m2.config.phase_windows_h == (0, 2) and m2.config.phase_min_pool == 5
        for k in m.gap_phase_samples:
            np.testing.assert_array_equal(m.gap_phase_samples[k], m2.gap_phase_samples[k])
        a = sample_event_sequence(m, "2020-01-01", "2020-12-31", seed=1)
        b = sample_event_sequence(m2, "2020-01-01", "2020-12-31", seed=1)
        pd.testing.assert_frame_equal(a, b)


# ── v1.0 freeze: defaults are R3, the legacy preset is v5 ────────────────────

class TestFrozenDefaults:
    def test_defaults_are_v1(self):
        c = ModelConfig()
        assert (c.gap_convention, c.gap_month, c.transition_pairs, c.transition_month, c.empty_row,
                c.sequence_order) == ("dry_hours", "first_dry_hour", "adjacent", "destination",
                                      "month_marginal", "destination")
        assert (c.type_sampling, c.snap_rule, c.timing) == ("markov", "nearest", "align")

    def test_legacy_preset_is_v5(self):
        c = ModelConfig(**LEGACY_SEQUENCING)
        assert (c.gap_convention, c.gap_month, c.transition_pairs, c.transition_month, c.empty_row,
                c.sequence_order) == ("legacy", "legacy", "legacy_filtered", "origin", "uniform", "legacy")

    def test_legacy_preset_differs_from_default(self):
        cat = _seasonal_types_catalog()
        a = sample_event_sequence(fit_semi_markov(cat, ModelConfig(condition_on="month", couple_event_attrs=True)),
                                  "2020-01-01", "2020-12-31", seed=2)
        b = sample_event_sequence(fit_semi_markov(cat, ModelConfig(condition_on="month", couple_event_attrs=True,
                                                                   **LEGACY_SEQUENCING)),
                                  "2020-01-01", "2020-12-31", seed=2)
        assert not a.equals(b)

    def test_old_model_json_loads_as_legacy(self, tmp_path):
        # a model saved before the revision has no sequencing keys: it must load as v5
        import json
        m = fit_semi_markov(_seasonal_types_catalog(), ModelConfig(condition_on="month", couple_event_attrs=True,
                                                                   **LEGACY_SEQUENCING))
        p = tmp_path / "old.json"
        m.save(str(p))
        raw = json.loads(p.read_text())
        for k in list(LEGACY_SEQUENCING) + ["type_sampling", "snap_rule", "snap_min_dry_hours",
                                            "snap_redraw_max", "timing", "phase_windows_h", "phase_min_pool"]:
            raw["config"].pop(k, None)
        p.write_text(json.dumps(raw))
        c = SemiMarkovModel.load(str(p)).config
        assert all(getattr(c, k) == v for k, v in LEGACY_SEQUENCING.items())
