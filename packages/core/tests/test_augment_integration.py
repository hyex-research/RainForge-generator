"""Integration of the geometric variants with the instantiator, the design
storms and the climatology multiplier."""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr

from rainforge_core.events import peak_areal_accumulation
from rainforge_core.generation import (
    SYMMETRIES, AugmentationConfig, ClimatologyMask, DesignStormConfig, TokenInstantiator,
    TranspositionConfig, build_climatology_mask_from_record, instantiate_event_with_transform,
    summarize_instantiation, synthesize_design_storms,
)
from rainforge_core.models import ModelConfig, fit_semi_markov, sample_event_sequence
from rainforge_core.retrieval import RetrievalConfig, TailConfig, build_retrieval_index, build_tail_pool

FEATURES = ["duration_hours", "total_volume", "peak_intensity", "mean_intensity", "wet_area_mean"]


def _setup(mini_project, augmentation, mode="tail", q=0.6):
    cat, paths = mini_project["catalog"], mini_project["event_paths"]
    model = fit_semi_markov(cat, ModelConfig(condition_on="season", couple_event_attrs=True))
    index = build_retrieval_index(cat, RetrievalConfig(features=FEATURES, month_window=3))
    seq = sample_event_sequence(model, "2011-01-01", "2011-06-01", seed=0)
    tcfg = TailConfig(threshold_quantile=q, k=5, min_pool=2, max_duration_ratio=None)
    mask = build_climatology_mask_from_record(mini_project["record"]) if mode != "off" else None
    inst = TokenInstantiator(cat, index, paths, top_k=5, tail_config=tcfg,
                             transposition=TranspositionConfig(mode=mode), mask=mask,
                             augmentation=augmentation)
    return seq, inst


class TestInstantiatorAugmentation:
    def test_tail_tokens_get_variants_and_records(self, mini_project):
        seq, inst = _setup(mini_project, AugmentationConfig(mode="tail"))
        recs = [inst.instantiate(r, seed=5)[1] for _, r in seq.iterrows()]
        tail = [r for r in recs if r["tail"]]
        ordinary = [r for r in recs if not r["tail"]]
        assert tail and ordinary
        for r in tail:
            assert r["symmetry"] in SYMMETRIES
            assert 1 <= r["n_admissible_symmetries"] <= 4 and "identity" in r["admissible_symmetries"]
            assert 0 <= r["warp_amplitude_cells"] <= r["warp_amplitude_max_cells"] + 1e-9
            assert r["warp_jacobian_min"] >= 0.5 - 1e-6 and r["warp_jacobian_max"] <= 2.0 + 1e-6
            assert r["warp_scale_cells"] >= 1.0 and 0 <= r["warp_fraction"] <= 1
            assert "self_registration_cells" in r
            if not r["alpha_clipped"]:
                # the factor comes after the geometry: the magnitude is still met
                pass
        for r in ordinary:
            assert "symmetry" not in r and "warp_amplitude_cells" not in r
        s = inst.summary()["augmentation"]
        assert s["mode"] == "tail" and s["warp_scale_cells"] >= 1.0
        agg = summarize_instantiation(recs)["augmentation"]
        assert agg["n_augmented"] == len(tail)
        assert sum(agg["symmetry_counts"].values()) == len(tail)

    def test_magnitude_met_after_geometry(self, mini_project):
        seq, inst = _setup(mini_project, AugmentationConfig(mode="tail", warp="fixed", warp_amplitude_cells=1.0))
        n = 0
        for _, row in seq.iterrows():
            da, info = inst.instantiate(row, seed=6)
            if info["tail"] and not info["alpha_clipped"]:
                got = peak_areal_accumulation(np.nan_to_num(da.values).mean(axis=(1, 2)))
                assert got == pytest.approx(float(row["peak24_areal"]), rel=1e-4)
                n += 1
        assert n > 0

    def test_off_and_identity_only_are_bit_identical(self, mini_project):
        seq, a = _setup(mini_project, None)
        _, b = _setup(mini_project, AugmentationConfig(mode="off"))
        _, c = _setup(mini_project, AugmentationConfig(mode="tail", symmetry="off", warp="off"))
        for _, row in seq.iterrows():
            da, ia = a.instantiate(row, seed=2)
            db, ib = b.instantiate(row, seed=2)
            dc, ic = c.instantiate(row, seed=2)
            assert np.array_equal(np.nan_to_num(da.values), np.nan_to_num(db.values))
            assert np.array_equal(np.nan_to_num(da.values), np.nan_to_num(dc.values))
            assert ia["event_id"] == ic["event_id"] and ia["shift_dy"] == ic["shift_dy"]
            if ic["tail"]:
                assert ic["symmetry"] == "identity" and ic["n_admissible_symmetries"] == 1
                assert "warp_amplitude_cells" not in ic

    def test_deterministic_and_symmetries_vary(self, mini_project):
        seq, a = _setup(mini_project, AugmentationConfig(mode="tail", symmetry="all", warp="off"))
        _, b = _setup(mini_project, AugmentationConfig(mode="tail", symmetry="all", warp="off"))
        syms = []
        for _, row in seq.iterrows():
            da, ia = a.instantiate(row, seed=9)
            db, ib = b.instantiate(row, seed=9)
            assert np.array_equal(np.nan_to_num(da.values), np.nan_to_num(db.values))
            if ia["tail"]:
                assert ia["n_admissible_symmetries"] == 4
                syms.append(ia["symmetry"])
        assert len(syms) >= 3

    def test_mode_all_without_pool_builds_geometry(self, mini_project):
        cat, paths = mini_project["catalog"], mini_project["event_paths"]
        index = build_retrieval_index(cat, RetrievalConfig(features=FEATURES, month_window=3))
        inst = TokenInstantiator(cat, index, paths, top_k=5,
                                 augmentation=AugmentationConfig(mode="all", warp="off"))
        model = fit_semi_markov(cat, ModelConfig(condition_on="season", couple_event_attrs=True))
        seq = sample_event_sequence(model, "2011-01-01", "2011-03-01", seed=0)
        recs = [inst.instantiate(r, seed=1)[1] for _, r in seq.iterrows()]
        assert all(r["symmetry"] in SYMMETRIES for r in recs)
        with pytest.raises(Exception):
            TokenInstantiator(cat, index, paths, top_k=5, augmentation=AugmentationConfig(mode="tail"))


class TestMultiplierWithSymmetry:
    def test_symmetry_multiplier(self):
        log_c = np.log(np.array([[1.0, 2.0, 4.0, 8.0]] * 3))
        mask = ClimatologyMask(log_c=log_c, source="t", smoothing=0.0, n_fields=1)
        assert np.array_equal(mask.multiplier(0, 0, "identity"), np.ones((3, 4)))
        m = mask.multiplier(0, 0, "flip_x")
        # a storm cell that sat over C=8 now sits over C=1: multiplied by 1/8
        assert np.allclose(m[:, 0], 1 / 8) and np.allclose(m[:, 3], 8.0)
        assert np.allclose(mask.multiplier(0, 0, "flip_y"), 1.0)          # C constant along y
        m2 = mask.multiplier(0, 1, "flip_x")
        assert np.allclose(m2[:, 1], 1.0 / 4)      # dest C=2, source: flipped column 0 -> C=8
        mb = mask.multiplier(0, 0, "flip_x", bound=2.0)
        assert mb.min() == pytest.approx(0.5) and mb.max() == pytest.approx(2.0)
        assert np.array_equal(mask.multiplier(0, 0, "flip_x", bound=1.0), m)   # bound <= 1: ignored

    def test_instantiate_applies_symmetry_then_multiplier(self, tmp_path):
        hours, ny, nx = 6, 3, 4
        times = np.arange(hours).astype("timedelta64[h]") + np.datetime64("2020-06-01")
        v = np.zeros((hours, ny, nx), dtype="float32"); v[:, 1, 0] = 4.0
        da = xr.DataArray(v, dims=["time", "y", "x"],
                          coords={"time": times, "y": np.arange(ny, dtype=float),
                                  "x": np.arange(nx, dtype=float)}, name="precip")
        p = str(tmp_path / "event_0000.zarr")
        da.to_dataset(name="precip").to_zarr(p, mode="w", consolidated=False)
        log_c = np.log(np.array([[1.0, 2.0, 4.0, 8.0]] * ny))
        mask = ClimatologyMask(log_c=log_c, source="t", smoothing=0.0, n_fields=1)
        out, info = instantiate_event_with_transform(
            0, {0: p}, symmetry="flip_x",
            shift_multiplier=lambda dy, dx: mask.multiplier(dy, dx, "flip_x"))
        assert info["symmetry"] == "flip_x" and info["shift_dy"] == 0 and info["identity"] is False
        # the wet cell moved from column 0 (C=1) to column 3 (C=8): value x 8
        assert np.allclose(out.values[:, 1, 3], 32.0) and float(out.values[:, :, :3].sum()) == 0.0
        assert info["shift_multiplier_max"] == pytest.approx(8.0)
        # a zero warp changes nothing and is not recorded
        out2, info2 = instantiate_event_with_transform(0, {0: p}, warp=(np.zeros((ny, nx)), np.zeros((ny, nx))))
        assert np.array_equal(out2.values, v) and "warped" not in info2 and info2["identity"]
        out3, info3 = instantiate_event_with_transform(0, {0: p}, symmetry="identity")
        assert np.array_equal(out3.values, v) and info3["symmetry"] == "identity" and info3["identity"]


class TestDesignAugmentation:
    def test_design_set_with_variants(self, mini_project):
        cat, paths = mini_project["catalog"], mini_project["event_paths"]
        pool = build_tail_pool(cat, TailConfig(threshold_quantile=0.6))
        mask = build_climatology_mask_from_record(mini_project["record"])
        rl = float(pool.members["peak24_areal"].median())
        acfg = AugmentationConfig(mode="tail", symmetry="all")
        recs, maps, summ = synthesize_design_storms(
            pool, paths, rl, DesignStormConfig(n_templates=8, max_peak_cell_ratio=None, seed=4),
            transposition=TranspositionConfig(mode="tail"), mask=mask, augmentation=acfg)
        assert summ["augmentation"]["mode"] == "tail"
        assert sum(summ["augmentation"]["symmetry_counts"].values()) == 8
        assert len({r["symmetry"] for r in recs}) >= 2
        for r in recs:
            assert r["achieved_areal"] == pytest.approx(rl, rel=1e-6)
            assert r["n_admissible_symmetries"] == 4
            assert r["warp_jacobian_min"] >= 0.5 - 1e-6 and r["warp_jacobian_max"] <= 2.0 + 1e-6
        # off: no augmentation keys, same as before
        recs0, _, s0 = synthesize_design_storms(
            pool, paths, rl, DesignStormConfig(n_templates=4, max_peak_cell_ratio=None, seed=4),
            transposition=TranspositionConfig(mode="tail"), mask=mask)
        assert s0["augmentation"] == {"mode": "off"} and all("symmetry" not in r for r in recs0)
