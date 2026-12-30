"""Tests for the constrained stochastic transposition."""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr

from rainforge_core.generation import (
    ClimatologyMask, TranspositionConfig, build_climatology_mask_from_events,
    build_climatology_mask_from_record, candidate_shifts, sample_shift, shift_field,
)
from rainforge_core.generation.transpose import _retained_fraction, cell_spacing, footprint_centroid


def _field(ny=12, nx=12, nt=4, cells=((2, 3),), value=5.0):
    v = np.zeros((nt, ny, nx), dtype="float32")
    for (y, x) in cells:
        v[:, y, x] = value
    return xr.DataArray(v, dims=["time", "y", "x"],
                        coords={"time": np.arange(nt).astype("timedelta64[h]") + np.datetime64("2020-01-01"),
                                "y": 10.0 + 0.1 * np.arange(ny), "x": 50.0 + 0.1 * np.arange(nx)})


class TestShiftField:
    def test_sign_convention_and_coords_kept(self):
        da = _field()
        out = shift_field(da, 1, -1)
        assert float(out[:, 3, 2].sum()) == pytest.approx(float(da[:, 2, 3].sum()))
        assert float(out.sum()) == pytest.approx(float(da.sum()))
        assert np.array_equal(out["y"].values, da["y"].values)
        assert np.array_equal(out["x"].values, da["x"].values)

    def test_zero_fill_when_leaving(self):
        da = _field(cells=((0, 0),))
        out = shift_field(da, -1, 0)
        assert float(out.sum()) == 0.0
        assert out.shape == da.shape

    def test_zero_shift_is_identity(self):
        da = _field()
        assert shift_field(da, 0, 0) is da

    def test_retained_fraction(self):
        acc = np.zeros((5, 5)); acc[0, :] = 1.0; acc[4, :] = 1.0
        assert _retained_fraction(acc, 1, 0) == pytest.approx(0.5)
        assert _retained_fraction(acc, 0, 0) == pytest.approx(1.0)
        assert _retained_fraction(acc, 5, 0) == 0.0


def _ridge_mask(ny=20, nx=20, x0=10.0, width=3.0):
    """ln C with a ridge along y (varying with x only)."""
    yy, xx = np.indices((ny, nx))
    logc = -((xx - x0) / width) ** 2
    return ClimatologyMask(log_c=logc, source="test", smoothing=0.0, n_fields=1)


class TestMaskConstraint:
    def test_shifts_follow_the_ridge(self):
        mask = _ridge_mask()
        acc = np.zeros((20, 20)); acc[8:13, 8:13] = 1.0        # storm centred on the ridge (x=10)
        cfg = TranspositionConfig(mode="tail", climatology="tolerance", placement="kernel",
                                  climatology_tolerance=np.log(1.3))
        rng = np.random.default_rng(0)
        shifts = [sample_shift(acc, mask, 5, rng, cfg)[:2] for _ in range(400)]
        dys = np.array([s[0] for s in shifts]); dxs = np.array([s[1] for s in shifts])
        assert np.abs(dxs).max() <= 1                     # ((dx)/3)^2 <= ln1.3 -> |dx| <= 1
        assert np.abs(dys).max() >= 2                     # free along the ridge
        assert np.hypot(dys, dxs).max() <= 5 + 1e-9
        assert abs(dys.mean()) < 1.0 and abs(dxs.mean()) < 0.5   # zero-centred

    def test_zero_shift_always_allowed(self):
        mask = _ridge_mask()
        acc = np.zeros((20, 20)); acc[10, 10] = 1.0
        cfg = TranspositionConfig(climatology="tolerance", climatology_tolerance=0.0,
                                  min_retained_volume=1.0)
        cands = candidate_shifts(acc, mask, 3, cfg)
        allowed = [(c["dy"], c["dx"]) for c in cands if c["allowed"]]
        assert (0, 0) in allowed
        # with zero tolerance only shifts along the exact ridge value survive: dx == 0
        assert all(dx == 0 for _, dx in allowed)

    def test_retention_floor(self):
        mask = ClimatologyMask(log_c=np.zeros((12, 12)), source="flat", smoothing=0.0, n_fields=1)
        acc = np.zeros((12, 12)); acc[0:4, 0:4] = 1.0             # storm in the corner
        cfg = TranspositionConfig(min_retained_volume=0.9, fill="zero")
        cands = candidate_shifts(acc, mask, 4, cfg)
        for c in cands:
            if c["allowed"] and (c["dy"] or c["dx"]):
                assert c["retained"] >= 0.9
        assert any(c["allowed"] and c["dy"] > 0 for c in cands)      # moving inward is fine (dry fill)
        assert not any(c["allowed"] and c["dy"] <= -2 for c in cands)  # moving out loses > 10%
        # with a mirrored fill the inward move copies the storm into the strip: rejected
        cands_r = candidate_shifts(acc, mask, 4, TranspositionConfig(min_retained_volume=0.9, fill="reflect"))
        inward = [c for c in cands_r if c["dy"] > 0 and c["dx"] == 0]
        assert all(c["fabricated"] > 0.1 and not c["allowed"] for c in inward)

    def test_footprint_anchor(self):
        mask = _ridge_mask()
        acc = np.zeros((20, 20)); acc[8:13, 8:13] = 1.0
        cfg = TranspositionConfig(climatology="tolerance", anchor="footprint",
                                  climatology_tolerance=np.log(1.3))
        rng = np.random.default_rng(1)
        dxs = [sample_shift(acc, mask, 5, rng, cfg)[1] for _ in range(300)]
        assert max(abs(d) for d in dxs) <= 1

    def test_deterministic(self):
        mask = _ridge_mask()
        acc = np.zeros((20, 20)); acc[8:13, 8:13] = 1.0
        cfg = TranspositionConfig()
        a = sample_shift(acc, mask, 5, np.random.default_rng(9), cfg)
        b = sample_shift(acc, mask, 5, np.random.default_rng(9), cfg)
        assert a[:2] == b[:2]

    def test_dry_field_no_shift(self):
        mask = _ridge_mask()
        assert sample_shift(np.zeros((20, 20)), mask, 5, np.random.default_rng(0),
                            TranspositionConfig())[:2] == (0, 0)

    def test_shape_mismatch_raises(self):
        mask = _ridge_mask()
        with pytest.raises(Exception):
            candidate_shifts(np.zeros((5, 5)), mask, 2, TranspositionConfig())


class TestMaskBuilders:
    def test_from_record_and_events(self, mini_project):
        rec = mini_project["record"]
        m = build_climatology_mask_from_record(rec, TranspositionConfig(climatology_smoothing=1.0))
        assert m.shape == (rec.sizes["y"], rec.sizes["x"])
        assert np.isfinite(m.log_c).all()
        ids = mini_project["catalog"]["event_id"].tolist()[:5]
        m2 = build_climatology_mask_from_events(mini_project["event_paths"], ids,
                                                TranspositionConfig(climatology_smoothing=0.0))
        assert m2.n_fields == 5 and m2.shape == m.shape

    def test_centroid_and_spacing(self):
        acc = np.zeros((6, 6)); acc[1, 4] = 2.0
        assert footprint_centroid(acc) == (1.0, 4.0)
        assert footprint_centroid(np.zeros((3, 3))) is None
        assert cell_spacing(_field()) == pytest.approx((0.1, 0.1))
        flipped = _field().assign_coords(y=10.0 - 0.1 * np.arange(12))
        assert cell_spacing(flipped) == pytest.approx((-0.1, 0.1))


class TestFillAndDailyResample:
    def test_reflect_fill_mirrors_edge(self):
        da = _field(ny=6, nx=6, nt=2, cells=((0, 0), (1, 1)), value=1.0)
        v = da.values.copy()
        v[:, :, :] = np.arange(36, dtype="float32").reshape(6, 6)
        da = da.copy(data=v)
        out = shift_field(da, 0, 2, fill="reflect")
        # content moved right by 2; column 0 mirrors column 2 of the ORIGINAL? np.pad reflect:
        # new column 0 = original column 2, new column 1 = original column 1
        assert np.array_equal(out.values[0][:, 2:], v[0][:, :4])
        assert np.array_equal(out.values[0][:, 0], v[0][:, 2])
        assert np.array_equal(out.values[0][:, 1], v[0][:, 1])
        assert shift_field(da, 0, 2, fill="zero").values[0][:, :2].sum() == 0.0

    def test_daily_resample_keeps_hour_of_day(self):
        from rainforge_core.generation.instantiate import _temporal_resample_daily
        nt = 120
        times = np.arange(nt).astype("timedelta64[h]") + np.datetime64("2020-01-01")
        hod = (np.arange(nt) % 24).astype("float32")           # value = hour of day
        da = xr.DataArray(np.broadcast_to(hod[:, None, None], (nt, 2, 2)).copy(),
                          dims=["time", "y", "x"],
                          coords={"time": times, "y": [0.0, 1.0], "x": [0.0, 1.0]})
        for target in (72, 96, 120, 168):
            out = _temporal_resample_daily(da, target)
            assert out.sizes["time"] == target
            assert np.array_equal(out.values[:, 0, 0], (np.arange(target) % 24))
        # a phase of +6: frame at target hour j takes source hour (j+6)%24
        out = _temporal_resample_daily(da, 72, phase_hours=6)
        assert np.array_equal(out.values[:, 0, 0], (np.arange(72) + 6) % 24)
        # short events fall back to hourly resampling
        short = da.isel(time=slice(0, 10))
        assert _temporal_resample_daily(short, 6).sizes["time"] == 6

    def test_daily_resample_keeps_peak_day(self):
        from rainforge_core.generation.instantiate import _temporal_resample_daily
        nt = 24 * 10
        times = np.arange(nt).astype("timedelta64[h]") + np.datetime64("2020-01-01")
        v = np.ones((nt, 2, 2), dtype="float32")
        v[24 * 6:24 * 7] = 50.0                                   # day 6 is the peak day
        da = xr.DataArray(v, dims=["time", "y", "x"],
                          coords={"time": times, "y": [0.0, 1.0], "x": [0.0, 1.0]})
        for target in (48, 72, 120, 400):
            out = _temporal_resample_daily(da, target)
            assert out.sizes["time"] == target
            assert float(out.max()) == 50.0                      # peak day present
            assert float(out.values[:, 0, 0].max()) == 50.0

    def test_edge_fill_repeats_boundary(self):
        da = _field(ny=6, nx=6, nt=1)
        v = np.arange(36, dtype="float32").reshape(1, 6, 6)
        da = da.copy(data=v)
        out = shift_field(da, 0, 2, fill="edge")
        assert np.array_equal(out.values[0][:, 2:], v[0][:, :4])
        assert np.array_equal(out.values[0][:, 0], v[0][:, 0])
        assert np.array_equal(out.values[0][:, 1], v[0][:, 0])



class TestRadiusInKm:
    def test_grid_cell_km(self):
        from rainforge_core.generation import grid_cell_km
        da = _field(ny=12, nx=12).assign_coords(y=50.0 + 0.1 * np.arange(12), x=10.0 + 0.1 * np.arange(12))
        ky, kx = grid_cell_km(da)
        assert ky == pytest.approx(11.132, rel=1e-3)
        assert kx == pytest.approx(11.132 * np.cos(np.deg2rad(50.55)), rel=1e-3)
        assert grid_cell_km(da, "km") == pytest.approx((0.1, 0.1))

    def test_candidates_are_a_disc_in_km(self):
        from rainforge_core.generation import candidate_shifts
        mask = ClimatologyMask(log_c=np.zeros((40, 40)), source="flat", smoothing=0.0, n_fields=1,
                               cell_km=(11.0, 7.0))
        acc = np.zeros((40, 40)); acc[18:22, 18:22] = 1.0
        cfg = TranspositionConfig(min_retained_volume=0.0)
        c = candidate_shifts(acc, mask, 33.0, cfg)
        assert max(abs(r["dy"]) for r in c) == 3          # 3 x 11 km
        assert max(abs(r["dx"]) for r in c) == 4          # 4 x 7 km
        assert all(r["km"] <= 33.0 + 1e-9 for r in c)

    def test_footprint_radius_and_bounds(self):
        from rainforge_core.generation import footprint_radius_km, shift_radius_km
        acc = np.zeros((30, 30)); acc[10:20, 10:20] = 2.0; acc[15, 15] = 4.0
        # cells >= half of the max (4): the 10 x 10 block -> area 100 km^2 at 1 km cells
        assert footprint_radius_km(acc, (1.0, 1.0), 0.5) == pytest.approx(np.sqrt(100 / np.pi))
        cfg = TranspositionConfig(radius_mode="footprint")
        r, fp = shift_radius_km(acc, (10.0, 10.0), cfg, tail=True)   # fp = 56.4 km -> 0.5 x = 28.2
        assert r == pytest.approx(0.5 * fp)
        r_small, _ = shift_radius_km(acc, (1.0, 1.0), cfg, tail=True)  # 0.5 x 5.6 km -> lower bound
        assert r_small == cfg.radius_min_km
        r_big, _ = shift_radius_km(acc, (100.0, 100.0), cfg, tail=True)
        assert r_big == cfg.radius_max_km
        fixed = TranspositionConfig(radius_mode="fixed", radius_km_tail=42.0)
        assert shift_radius_km(acc, (10.0, 10.0), fixed, tail=True)[0] == 42.0

    def test_kernel_in_km_and_zero_centred(self):
        mask = ClimatologyMask(log_c=np.zeros((40, 40)), source="flat", smoothing=0.0, n_fields=1,
                               cell_km=(10.0, 10.0))
        acc = np.zeros((40, 40)); acc[18:22, 18:22] = 1.0
        cfg = TranspositionConfig(min_retained_volume=0.0, placement="kernel")
        rng = np.random.default_rng(0)
        draws = [sample_shift(acc, mask, 50.0, rng, cfg) for _ in range(800)]
        km = np.array([d[2]["shift_km"] for d in draws])
        assert km.max() <= 50.0 + 1e-9
        assert abs(np.mean([d[0] for d in draws])) < 0.3 and abs(np.mean([d[1] for d in draws])) < 0.3
