"""Tests for the extended instantiation, the token instantiator and design storms."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from rainforge_core.events import PEAK_AREAL_COLUMN, add_tail_features, peak_areal_accumulation
from rainforge_core.evaluation import fit_pot, per_event_peaks, rl_from_pot
from rainforge_core.generation import (
    DesignStormConfig, TokenInstantiator, TranspositionConfig,
    build_climatology_mask_from_record, eligible_templates, instantiate_event, instantiate_event_with_transform,
    summarize_instantiation, synthesize_design_storms,
)
from rainforge_core.models import ModelConfig, fit_semi_markov, sample_event_sequence
from rainforge_core.retrieval import (
    RetrievalConfig, TailConfig, build_retrieval_index, build_tail_pool, build_token,
    retrieve_similar_events, select_best_match,
)

FEATURES = ["duration_hours", "total_volume", "peak_intensity", "mean_intensity", "wet_area_mean"]


def _uniform_event(tmp_path, hours=6, ny=3, nx=4, value=5.0):
    times = np.arange(hours).astype("timedelta64[h]") + np.datetime64("2020-06-01")
    da = xr.DataArray(np.full((hours, ny, nx), value, dtype="float32"), dims=["time", "y", "x"],
                      coords={"time": times, "y": np.arange(ny, dtype=float),
                              "x": np.arange(nx, dtype=float)}, name="precip")
    p = str(tmp_path / "event_0000.zarr")
    da.to_dataset(name="precip").to_zarr(p, mode="w", consolidated=False)
    return {0: p}


class TestInstantiateExtensions:
    def test_shift_then_scale_on_peak24(self, tmp_path):
        paths = _uniform_event(tmp_path)
        da, info = instantiate_event_with_transform(
            0, paths, shift=(0, 1), target_peak24=12.0, intensity_bounds=(0.5, 2.0))
        assert info["shift_retained"] == pytest.approx(0.75)
        assert info["rescale_on"] == "peak24_areal"
        # after the shift the 6-h total of the domain mean is 6*5*0.75 = 22.5 -> factor 12/22.5
        assert info["alpha"] == pytest.approx(12.0 / 22.5)
        achieved = peak_areal_accumulation(np.nan_to_num(da.values).mean(axis=(1, 2)))
        assert achieved == pytest.approx(12.0)
        assert info["identity"] is False
        assert float(da[:, :, 0].sum()) == 0.0        # vacated column is dry

    def test_bounds_clip(self, tmp_path):
        paths = _uniform_event(tmp_path)
        _, info = instantiate_event_with_transform(0, paths, target_peak24=1000.0,
                                                   intensity_bounds=(0.5, 2.0))
        assert info["alpha"] == 2.0 and info["alpha_clipped"]

    def test_defaults_reproduce_plain_path(self, tmp_path):
        paths = _uniform_event(tmp_path)
        a = instantiate_event(0, paths, target_duration=9, target_mean_intensity=7.0)
        b, info = instantiate_event_with_transform(0, paths, target_duration=9,
                                                   target_mean_intensity=7.0)
        assert np.array_equal(a.values, b.values)
        assert info["shift_dy"] == 0 and info["rescale_on"] == "mean_intensity"
        assert info["centroid_y"] == pytest.approx(1.0) and info["centroid_x"] == pytest.approx(1.5)

    def test_shift_sampler_is_called_with_footprint(self, tmp_path):
        paths = _uniform_event(tmp_path)
        seen = {}

        def sampler(acc):
            seen["shape"] = acc.shape
            return 1, 0, {"shift_n_allowed": 3, "shift_retained": 2 / 3, "shift_dlogc": 0.0,
                          "shift_max": 1, "shift_dy": 1, "shift_dx": 0}

        da, info = instantiate_event_with_transform(0, paths, shift_sampler=sampler)
        assert seen["shape"] == (3, 4)
        assert info["shift_dy"] == 1 and float(da[:, 0, :].sum()) == 0.0


class TestFeatureConsistency:
    def test_extraction_equals_pot_peaks_and_augmentation(self, mini_project):
        rec, cat, cfg = mini_project["record"], mini_project["untyped"], mini_project["config"]
        m = np.nan_to_num(rec.mean(dim=["y", "x"]).values.astype(float), nan=0.0)
        t = pd.to_datetime(rec["time"].values).to_numpy()
        peaks = per_event_peaks(m, t, cat)
        assert np.allclose(peaks, cat[PEAK_AREAL_COLUMN].to_numpy(), atol=2e-4)
        stripped = cat.drop(columns=[PEAK_AREAL_COLUMN, "centroid_y", "centroid_x"])
        aug = add_tail_features(stripped, mini_project["event_paths"], cfg)
        assert np.allclose(aug[PEAK_AREAL_COLUMN], cat[PEAK_AREAL_COLUMN], atol=1e-6)
        assert np.allclose(aug["centroid_y"], cat["centroid_y"], atol=1e-6)
        for c in stripped.columns:
            assert (aug[c].values == stripped[c].values).all()

    def test_pot_recovers_shape(self):
        from scipy.stats import genpareto
        rng = np.random.default_rng(0)
        peaks = np.concatenate([rng.uniform(0, 1, 2000),
                                1.0 + genpareto.rvs(0.1, scale=5.0, size=400, random_state=1)])
        fit = fit_pot(peaks, 1 - 400 / 2400, n_years=24)
        assert fit is not None
        u, xi, sigma, lam = fit
        assert abs(xi - 0.1) < 0.15 and 3.5 < sigma < 6.5
        assert rl_from_pot(u, xi, sigma, lam, 100) < rl_from_pot(u, xi, sigma, lam, 1000)


def _setup(mini_project, tail=True, mode="off"):
    cat = mini_project["catalog"]
    paths = mini_project["event_paths"]
    model = fit_semi_markov(cat, ModelConfig(condition_on="season", couple_event_attrs=True))
    index = build_retrieval_index(cat, RetrievalConfig(features=FEATURES, month_window=3))
    seq = sample_event_sequence(model, "2011-01-01", "2011-04-01", seed=0)
    tcfg = TailConfig(threshold_quantile=0.8, k=5, min_pool=2, duration_mode="native",
                      max_duration_ratio=None) if tail else None
    mask = build_climatology_mask_from_record(mini_project["record"]) if mode != "off" else None
    inst = TokenInstantiator(cat, index, paths, top_k=5, tail_config=tcfg,
                             transposition=TranspositionConfig(mode=mode, radius_mode="fixed",
                                                               radius_km_tail=35.0,
                                                               radius_km_all=12.0),
                             mask=mask)
    return cat, paths, index, seq, inst


class TestTokenInstantiator:
    def test_plain_mode_matches_reference_path(self, mini_project):
        cat, paths, index, seq, inst = _setup(mini_project, tail=False, mode="off")
        assert len(seq) > 0
        for _, row in seq.iterrows():
            da, info = inst.instantiate(row, seed=0)
            tok = build_token(row, cat, FEATURES)
            cands = retrieve_similar_events(tok, index, top_k=5)
            tdur = max(1, int(round(row["duration_hours"])))
            eid = int(select_best_match(cands, strategy="nearest", seed=0 + int(row["event_id"]),
                                        target_duration=tdur)["event_id"])
            ref = instantiate_event(eid, paths, target_duration=tdur,
                                    target_mean_intensity=float(row["mean_intensity"]))
            assert info["event_id"] == eid
            assert np.array_equal(np.nan_to_num(da.values), np.nan_to_num(ref.values))
            assert info["tail"] is False and info["shift_dy"] == 0

    def test_tail_tokens_use_other_pool_members(self, mini_project):
        cat, paths, index, seq, inst = _setup(mini_project, tail=True, mode="off")
        pool_ids = set(inst.pool.members["event_id"])
        n_tail = 0
        for _, row in seq.iterrows():
            da, info = inst.instantiate(row, seed=1)
            if info["tail"]:
                n_tail += 1
                assert info["event_id"] in pool_ids
                assert info["event_id"] != info["source_event_id"]
                assert not info["self_match"]
                lo, hi = inst.pool.config.alpha_bounds
                assert lo <= info["alpha"] <= hi
                assert info["rescale_on"] == "peak24_areal"
                if not info["alpha_clipped"]:
                    got = peak_areal_accumulation(np.nan_to_num(da.values).mean(axis=(1, 2)))
                    assert got == pytest.approx(float(row["peak24_areal"]), rel=1e-4)
            else:
                assert info["self_match"]      # nearest rule reuses the source verbatim
        assert n_tail > 0

    def test_transposition_modes(self, mini_project):
        cat, paths, index, seq, inst_all = _setup(mini_project, tail=True, mode="all")
        _, _, _, _, inst_tail = _setup(mini_project, tail=True, mode="tail")
        for _, row in seq.iterrows():
            _, a = inst_all.instantiate(row, seed=2)
            _, t = inst_tail.instantiate(row, seed=2)
            r = 35.0 if a["tail"] else 12.0
            assert a["shift_radius_km"] == r
            assert a["shift_km"] <= r + 1e-9
            assert a["shift_retained"] >= 0.85 - 1e-9
            if t["tail"]:
                assert t["shift_radius_km"] == 35.0
            else:
                assert t["shift_dy"] == 0 and t["shift_dx"] == 0 and "shift_radius_km" not in t
        s = summarize_instantiation([inst_all.instantiate(r, seed=2)[1] for _, r in seq.iterrows()])
        assert s["shift"]["all"]["n_eligible"] == len(seq)
        assert "tail" in s and s["sources"]["tail"]["self_match_frac"] == 0.0

    def test_summary_is_jsonable(self, mini_project):
        import json
        _, _, _, _, inst = _setup(mini_project, tail=True, mode="tail")
        json.dumps(inst.summary())


class TestDesignStorms:
    def test_templates_hit_return_level(self, mini_project):
        cat, paths = mini_project["catalog"], mini_project["event_paths"]
        pool = build_tail_pool(cat, TailConfig(threshold_quantile=0.7))
        rl = float(pool.members["peak24_areal"].median()) * 1.2
        recs, maps, summ = synthesize_design_storms(
            pool, paths, rl, DesignStormConfig(n_templates=6, max_scale=2.0, seed=3))
        assert len(recs) == 6 and len(maps) == 6
        assert summ["n_eligible"] >= 3                      # not starved: no fallback
        for r in recs:
            assert r["achieved_areal"] == pytest.approx(rl, rel=1e-6)
            assert r["scale_factor"] <= 2.0 + 1e-9
            assert r["magnitude"] >= rl / 2.0
            assert maps[r["template_index"]].shape == (12, 12)
            assert float(maps[r["template_index"]].mean()) == pytest.approx(rl, rel=1e-5)
        assert summ["n_distinct_sources"] >= 2
        assert summ["n_eff_sources"] <= summ["n_distinct_sources"] + 1e-9

    def test_starved_pool_falls_back_to_largest(self, mini_project):
        cat, paths = mini_project["catalog"], mini_project["event_paths"]
        pool = build_tail_pool(cat, TailConfig(threshold_quantile=0.7))
        rl = float(pool.members["peak24_areal"].max()) * 1.9      # only the largest is eligible
        recs, _, summ = synthesize_design_storms(
            pool, paths, rl, DesignStormConfig(n_templates=4, max_scale=2.0, min_templates=3, seed=0))
        assert summ["n_eligible"] == 3
        top3 = set(pool.members.sort_values("peak24_areal", ascending=False).head(3)["event_id"])
        assert {r["event_id"] for r in recs} <= top3
        assert max(r["scale_factor"] for r in recs) > 2.0      # the fallback is reported, not hidden

    def test_more_templates_than_eligible(self, mini_project):
        cat, paths = mini_project["catalog"], mini_project["event_paths"]
        pool = build_tail_pool(cat, TailConfig(threshold_quantile=0.9))
        rl = float(pool.members["peak24_areal"].max()) * 1.9
        recs, _, summ = synthesize_design_storms(
            pool, paths, rl, DesignStormConfig(n_templates=12, max_scale=2.0, min_templates=3, seed=0))
        assert len(recs) == 12
        assert summ["n_distinct_sources"] == summ["n_eligible"]

    def test_peak_cell_cap(self, mini_project):
        cat, paths = mini_project["catalog"], mini_project["event_paths"]
        pool = build_tail_pool(cat, TailConfig(threshold_quantile=0.7))
        rl = float(pool.members["peak24_areal"].median()) * 1.2
        obs_max = float(mini_project["record"].max())
        elig_free, fb_free = eligible_templates(pool, rl, DesignStormConfig(max_peak_cell_ratio=None))
        elig_cap, fb_cap = eligible_templates(pool, rl, DesignStormConfig(max_peak_cell_ratio=0.5),
                                              obs_max_cell=obs_max)
        assert len(elig_cap) <= len(elig_free)
        if not fb_cap:
            f = rl / elig_cap["peak24_areal"].to_numpy()
            assert np.all(f * elig_cap["peak_intensity"].to_numpy() <= 0.5 * obs_max + 1e-9)
        recs, _, summ = synthesize_design_storms(
            pool, paths, rl, DesignStormConfig(n_templates=5, max_peak_cell_ratio=1.0, seed=2),
            obs_max_cell=obs_max)
        if not summ["fallback_largest"]:
            assert all(r["peak_cell_vs_obs"] <= 1.0 + 1e-9 for r in recs)
            assert summ["n_peak_cell_over_record"] == 0

    def test_with_transposition(self, mini_project):
        cat, paths = mini_project["catalog"], mini_project["event_paths"]
        pool = build_tail_pool(cat, TailConfig(threshold_quantile=0.7))
        mask = build_climatology_mask_from_record(mini_project["record"])
        rl = float(pool.members["peak24_areal"].median())
        recs, _, summ = synthesize_design_storms(
            pool, paths, rl, DesignStormConfig(n_templates=8, seed=1),
            transposition=TranspositionConfig(mode="tail"), mask=mask)
        for r in recs:
            assert r["achieved_areal"] == pytest.approx(rl, rel=1e-6)
            assert r["shift_retained"] >= 0.85 - 1e-9
        assert summ["transposition_mode"] == "tail"


class TestNativeDuration:
    def test_drop_leading_hours(self, tmp_path):
        paths = _uniform_event(tmp_path, hours=30)
        da, info = instantiate_event_with_transform(0, paths, drop_leading_hours=5)
        assert da.sizes["time"] == 25 and info["drop_leading_hours"] == 5
        assert info["realized_duration"] == 25 and info["target_duration"] is None

    def test_native_mode_keeps_analog_length_and_phase(self, mini_project):
        cat, paths, index, seq, inst = _setup(mini_project, tail=True, mode="off")
        assert inst.pool.config.duration_mode == "native"      # set explicitly in _setup
        catm = cat.set_index("event_id")
        n = 0
        for _, row in seq.iterrows():
            da, info = inst.instantiate(row, seed=4)
            if info["tail"]:
                n += 1
                src_len = int(catm.loc[info["event_id"], "duration_hours"])
                assert info["realized_duration"] == src_len - info["drop_leading_hours"]
                h_tok = int(pd.Timestamp(row["start_time"]).hour)
                h_src = int(catm.loc[info["event_id"], "start_hour"])
                if info["drop_leading_hours"]:
                    assert info["drop_leading_hours"] == (h_tok - h_src) % 24
                    # first kept frame was observed at clock hour h_tok
                    assert (h_src + info["drop_leading_hours"]) % 24 == h_tok
        assert n > 0


class TestDefaultTailMode:
    def test_default_duration_mode_is_native(self):
        assert TailConfig().duration_mode == "native"

    def test_token_daily_keeps_token_duration(self, mini_project):
        cat = mini_project["catalog"]; paths = mini_project["event_paths"]
        model = fit_semi_markov(cat, ModelConfig(condition_on="season", couple_event_attrs=True))
        index = build_retrieval_index(cat, RetrievalConfig(features=FEATURES, month_window=3))
        seq = sample_event_sequence(model, "2011-01-01", "2011-04-01", seed=0)
        cfg = TailConfig(threshold_quantile=0.8, k=5, min_pool=2, max_duration_ratio=None,
                         duration_mode="token_daily")
        assert cfg.duration_mode == "token_daily" and cfg.alpha_bounds == (0.5, 2.0)
        inst = TokenInstantiator(cat, index, paths, top_k=5, tail_config=cfg)
        assert inst.transposition.fill == "reflect"
        n = 0
        for _, row in seq.iterrows():
            da, info = inst.instantiate(row, seed=11)
            if info["tail"]:
                n += 1
                assert info["realized_duration"] == max(1, int(round(float(row["duration_hours"]))))
                assert info["resample"] in ("daily", "hourly")
                assert 0.5 - 1e-9 <= info["alpha"] <= 2.0 + 1e-9
        assert n > 0
