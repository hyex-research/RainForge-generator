"""Tests of the geometric augmentation: symmetries, deformation, self-registration."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from rainforge_core.generation.augment import (
    SYMMETRIES, AugmentationConfig, admissible_symmetries, apply_symmetry, apply_symmetry_2d,
    jacobian_det, pool_geometry, sample_warp, self_registration_amplitude, storm_geometry,
    summarize_augmentation, symmetry_axis, symmetry_velocity, warp_field,
)


def _moving_blob(nt=30, ny=30, nx=30, vy=0.0, vx=0.4, y0=15, x0=8, sy=2.0, sx=3.0, angle=0.0):
    """A Gaussian blob (axes sy, sx, rotated by angle) moving with (vy, vx) cells/h."""
    yy, xx = np.indices((ny, nx), dtype=float)
    v = np.zeros((nt, ny, nx))
    c, s = np.cos(angle), np.sin(angle)
    for t in range(nt):
        dy, dx = yy - (y0 + vy * t), xx - (x0 + vx * t)
        u = c * dx + s * dy            # along the major axis
        w = -s * dx + c * dy
        v[t] = 10.0 * np.exp(-0.5 * ((u / sx) ** 2 + (w / sy) ** 2))
    return v


class TestSymmetries:
    def test_apply_and_velocity_are_consistent(self):
        v = _moving_blob()
        for name in SYMMETRIES:
            w = apply_symmetry(v, name)
            assert w.shape == v.shape and np.array_equal(apply_symmetry_2d(v[3], name), w[3])
            g = storm_geometry(w, (1.0, 1.0))
            vy, vx = symmetry_velocity(0.0, 0.4, name)
            assert g["vy"] == pytest.approx(vy, abs=0.02) and g["vx"] == pytest.approx(vx, abs=0.02)
        assert apply_symmetry(v, "identity") is v
        with pytest.raises(Exception):
            apply_symmetry(v, "rot90")

    def test_axis_transform(self):
        v = _moving_blob(vx=0.0, angle=np.pi / 6, sx=6.0, sy=1.5, y0=15, x0=15)
        g = storm_geometry(v, (1.0, 1.0))
        assert g["axis"] == pytest.approx(np.pi / 6, abs=0.03) and g["coherence"] > 0.8
        for name in SYMMETRIES:
            gw = storm_geometry(apply_symmetry(v, name), (1.0, 1.0))
            assert gw["axis"] == pytest.approx(symmetry_axis(g["axis"], name), abs=0.03)
        assert symmetry_axis(0.2, "rot180") == pytest.approx(0.2)
        assert symmetry_axis(0.2, "flip_x") == pytest.approx(np.pi - 0.2)

    def test_geometry_of_round_stationary_storm(self):
        v = _moving_blob(vx=0.0, sy=3.0, sx=3.0, x0=15)
        g = storm_geometry(v, (1.0, 1.0))
        assert g["track_cells"] < 1e-6 and g["coherence"] < 0.05
        assert g["axis_sigma"] > 0.9 * np.pi / 2
        assert g["r_half_cells"] > 0


class TestAdmissibility:
    def _pool(self, directions, sigma=0.15, axes=None, axis_sigma=None, track=20.0):
        n = len(directions)
        axes = [0.0] * n if axes is None else axes
        axis_sigma = [np.pi / 2] * n if axis_sigma is None else axis_sigma
        return pd.DataFrame({"event_id": range(n), "vy": np.sin(directions), "vx": np.cos(directions),
                             "speed_km_h": 10.0, "track_cells": track, "direction": directions,
                             "direction_sigma": sigma, "axis": axes, "axis_sigma": axis_sigma,
                             "coherence": 0.0, "r_half_cells": 3.0, "warp_amplitude_cells": 1.0})

    def test_westerly_pool_keeps_eastward_motion(self):
        pool = self._pool(np.deg2rad([0, 10, -10, 20, -5]))           # all move +x
        geom = {"vy": 0.05, "vx": 1.0, "track_cells": 20.0, "direction": np.arctan2(0.05, 1.0),
                "direction_sigma": 0.1, "axis": 0.0, "axis_sigma": np.pi / 2}
        adm = admissible_symmetries(geom, pool)
        assert "identity" in adm and "flip_y" in adm                   # mirror across the motion axis
        assert "flip_x" not in adm and "rot180" not in adm            # would reverse the motion
        assert admissible_symmetries(geom, pool, AugmentationConfig(symmetry="all")) == list(SYMMETRIES)
        assert admissible_symmetries(geom, pool, AugmentationConfig(symmetry="off")) == ["identity"]

    def test_stationary_storm_free_in_motion(self):
        pool = self._pool(np.deg2rad([0, 10, -10]))
        geom = {"vy": 0.0, "vx": 0.0, "track_cells": 0.2, "direction": 0.0, "direction_sigma": np.pi,
                "axis": 0.0, "axis_sigma": np.pi / 2}
        assert admissible_symmetries(geom, pool) == list(SYMMETRIES)

    def test_orientation_window(self):
        # every pool storm is a band at 45 degrees with a sharp orientation
        pool = self._pool(np.deg2rad([0, 0, 0]), axes=[np.pi / 4] * 3, axis_sigma=[0.15] * 3, track=0.0)
        geom = {"vy": 0.0, "vx": 0.0, "track_cells": 0.0, "direction": 0.0, "direction_sigma": np.pi,
                "axis": np.pi / 4, "axis_sigma": 0.1}
        adm = admissible_symmetries(geom, pool)
        assert "rot180" in adm                     # keeps the axis
        assert "flip_x" not in adm and "flip_y" not in adm   # would turn the band to -45 degrees

    def test_anisotropic_cells_use_km_directions(self):
        pool = self._pool(np.deg2rad([45.0]), sigma=0.05)
        geom = {"vy": 1.0, "vx": 1.0, "track_cells": 20.0, "direction": np.pi / 4,
                "direction_sigma": 0.05, "axis": 0.0, "axis_sigma": np.pi / 2}
        # in km the same index velocity points elsewhere when cells are not square
        assert "identity" in admissible_symmetries(geom, pool, cell_km=(1.0, 1.0))
        adm = admissible_symmetries(geom, pool, cell_km=(1.0, 3.0))
        assert adm == ["identity"] or "identity" in adm


class TestWarp:
    def test_off_and_zero_amplitude_are_identity(self):
        uy, ux, info = sample_warp((20, 20), 3.0, np.random.default_rng(0), draw="off")
        assert not np.any(uy) and not np.any(ux) and info["warp_amplitude_cells"] == 0.0
        v = np.random.default_rng(1).random((4, 20, 20))
        assert warp_field(v, uy, ux) is v
        uy, ux, info = sample_warp((20, 20), 3.0, np.random.default_rng(0), draw="fixed", amplitude_cells=0.0)
        assert not np.any(uy) and info["warp_amplitude_cells"] == 0.0
        with pytest.raises(Exception):
            sample_warp((20, 20), 3.0, np.random.default_rng(0), draw="fixed")
        with pytest.raises(Exception):
            sample_warp((20, 20), 3.0, np.random.default_rng(0), draw="auto")

    def test_rules_share_the_field_shape_and_respect_the_bound(self):
        rng = lambda: np.random.default_rng(5)
        um = sample_warp((30, 30), 4.0, rng(), 2.0, "max")
        uu = sample_warp((30, 30), 4.0, rng(), 2.0, "uniform")
        uf = sample_warp((30, 30), 4.0, rng(), 2.0, "fixed", amplitude_cells=0.5)
        amax = um[2]["warp_amplitude_max_cells"]
        assert amax > 0 and um[2]["warp_amplitude_cells"] == pytest.approx(amax, rel=1e-6)
        assert um[2]["warp_fraction"] == pytest.approx(1.0)
        # same seed: same shape of field, different amplitude
        for a, b in ((um, uu), (um, uf)):
            if b[2]["warp_amplitude_cells"] > 0:
                assert np.allclose(a[0] / a[2]["warp_amplitude_cells"], b[0] / b[2]["warp_amplitude_cells"], atol=1e-9)
        assert 0 <= uu[2]["warp_amplitude_cells"] <= amax + 1e-9 and 0 <= uu[2]["warp_fraction"] <= 1
        assert uf[2]["warp_amplitude_cells"] == pytest.approx(0.5, rel=1e-6) and not uf[2]["warp_scaled_down"]
        big = sample_warp((30, 30), 4.0, rng(), 2.0, "fixed", amplitude_cells=50.0)
        assert big[2]["warp_scaled_down"] == 1 and big[2]["warp_amplitude_cells"] == pytest.approx(amax, rel=1e-6)
        for out in (um, uu, uf, big):
            uy, ux, info = out
            assert abs(uy.mean()) < 1e-9 and abs(ux.mean()) < 1e-9
            assert info["warp_jacobian_min"] >= 0.5 - 1e-6 and info["warp_jacobian_max"] <= 2.0 + 1e-6
        # at the maximum the bound is attained on one side
        assert min(um[2]["warp_jacobian_min"] - 0.5, 2.0 - um[2]["warp_jacobian_max"]) < 1e-3
        # a tighter bound admits less
        tight = sample_warp((30, 30), 4.0, rng(), 1.2, "max")
        assert tight[2]["warp_amplitude_max_cells"] < amax
        # uniform draws spread over [0, amax]
        fr = [sample_warp((16, 16), 3.0, np.random.default_rng(i), 2.0, "uniform")[2]["warp_fraction"]
              for i in range(200)]
        assert 0.4 < np.mean(fr) < 0.6 and min(fr) < 0.1 and max(fr) > 0.9

    def test_jacobian_helpers(self):
        J = jacobian_det(np.zeros((5, 5)), np.zeros((5, 5)))
        assert np.allclose(J, 1.0)
        # a pure stretch u_x = 0.1 x has det 1.1
        xx = np.indices((5, 5), dtype=float)[1]
        assert np.allclose(jacobian_det(np.zeros((5, 5)), 0.1 * xx), 1.1)
        from rainforge_core.generation.augment import max_admissible_amplitude
        unit = np.stack([np.zeros((5, 5)), xx - xx.mean()])
        unit /= np.sqrt((unit ** 2).mean())
        # u_x = A * c * x: det = 1 + A c; the bound 2 is reached at A = 1/c
        c = float(unit[1][0, 1] - unit[1][0, 0])
        assert max_admissible_amplitude(unit, 2.0) == pytest.approx(1.0 / c, rel=1e-6)
        assert max_admissible_amplitude(unit, 1.0) == 0.0

    def test_warp_keeps_hours_aligned_and_mass_roughly(self):
        v = _moving_blob(nt=12, ny=30, nx=30, y0=15, x0=10)
        uy, ux, info = sample_warp((30, 30), 5.0, np.random.default_rng(3), 2.0, "max")
        w = warp_field(v, uy, ux)
        assert w.shape == v.shape and w.min() >= 0
        # nearest-neighbour: every value of the variant occurs in the source frame
        assert all(set(np.unique(w[t])) <= set(np.unique(v[t])) for t in range(0, 12, 4))
        # a moving blob samples different local area changes: its total ratio
        # drifts, but stays within the Jacobian bound [1/2, 2]
        ratio = w.sum(axis=(1, 2)) / v.sum(axis=(1, 2))
        assert np.all((ratio > 0.5) & (ratio < 2.0))
        # the same warp at every hour: a stationary storm keeps a constant ratio
        vs = _moving_blob(nt=6, ny=30, nx=30, vx=0.0, y0=15, x0=15)
        rs = warp_field(vs, uy, ux).sum(axis=(1, 2)) / vs.sum(axis=(1, 2))
        assert rs.std() < 1e-12
        # a constant displacement is a shift: warp_field(v, 0, 1)[y, x] = v[y, x + 1]
        s = warp_field(v, np.zeros((30, 30)), np.ones((30, 30)))
        assert np.allclose(s[:, :, :-1], v[:, :, 1:], atol=1e-9)
        with pytest.raises(Exception):
            warp_field(v, np.zeros((3, 3)), np.zeros((3, 3)))


class TestSelfRegistration:
    def test_translating_storm_has_no_residual(self):
        v = _moving_blob(nt=24, ny=30, nx=30, vx=0.3, y0=15, x0=6, sy=3.0, sx=3.0)
        amp = self_registration_amplitude(v, 5.0)
        assert np.isfinite(amp) and amp <= 0.5

    def test_deforming_storm_has_a_residual(self):
        # a blob that stretches along x in its second half: blocks move apart
        ny = nx = 30
        yy, xx = np.indices((ny, nx), dtype=float)
        v = np.zeros((24, ny, nx))
        for t in range(24):
            sx = 2.0 + 0.5 * t
            v[t] = 10 * np.exp(-0.5 * (((xx - 15) / sx) ** 2 + ((yy - 15) / 3.0) ** 2))
        amp = self_registration_amplitude(v, 5.0)
        assert np.isfinite(amp) and amp > 0.5

    def test_too_short_or_dry(self):
        assert np.isnan(self_registration_amplitude(np.zeros((3, 8, 8)), 3.0))
        assert np.isnan(self_registration_amplitude(np.zeros((30, 8, 8)), 3.0))

    def test_pool_geometry_on_project(self, mini_project):
        from rainforge_core.retrieval import TailConfig, build_tail_pool
        pool = build_tail_pool(mini_project["catalog"], TailConfig(threshold_quantile=0.7))
        df = pool_geometry(pool.members, mini_project["event_paths"], (10.0, 10.0))
        assert len(df) == pool.size and set(df["event_id"]) == set(pool.members["event_id"])
        assert df.attrs["warp_scale_cells"] >= 1.0
        assert (df["direction_sigma"] <= np.pi + 1e-9).all() and (df["axis_sigma"] <= np.pi / 2 + 1e-9).all()
        amp = df["warp_amplitude_cells"]
        assert amp.notna().any()
        assert summarize_augmentation([])["n_augmented"] == 0


class TestDensitySymmetryDraw:
    def _pool(self, directions, sigma, axes=None, axis_sigma=None, track=20.0):
        from rainforge_core.generation.augment import symmetry_ratios
        n = len(directions)
        axes = [0.0] * n if axes is None else axes
        axis_sigma = [np.pi] * n if axis_sigma is None else axis_sigma   # pi: no orientation information
        return pd.DataFrame({"event_id": range(n), "vy": np.sin(directions), "vx": np.cos(directions),
                             "speed_km_h": 10.0, "track_cells": track, "direction": directions,
                             "direction_sigma": sigma, "axis": axes, "axis_sigma": axis_sigma,
                             "coherence": 0.0, "r_half_cells": 3.0, "warp_amplitude_cells": 1.0})

    def test_ratios_follow_the_pool_density(self):
        from rainforge_core.generation.augment import symmetry_ratios
        rng = np.random.default_rng(0)
        dirs = rng.vonmises(0.0, 8.0, 300)                       # everyone moves +x
        pool = self._pool(dirs, 0.2)
        geom = {"vy": 0.05, "vx": 1.0, "track_cells": 20.0, "direction": np.arctan2(0.05, 1.0),
                "direction_sigma": 0.1, "axis": 0.0, "axis_sigma": np.pi}
        r = symmetry_ratios(geom, pool)
        assert r["identity"] == 1.0
        assert r["flip_x"] < 1e-3 and r["rot180"] < 1e-3            # reversed motion: density ~ 0
        assert 0.8 < r["flip_y"] < 1.25                               # mirror across the motion axis
        # stationary storm, no orientation information: every ratio is one
        still = dict(geom, track_cells=0.0)
        assert all(abs(v - 1.0) < 1e-9 for v in symmetry_ratios(still, pool).values())

    def test_draw_keeps_the_population_direction_distribution(self):
        from rainforge_core.generation.augment import draw_symmetry, symmetry_velocity
        rng = np.random.default_rng(1)
        dirs = rng.vonmises(0.4, 3.0, 400)
        pool = self._pool(dirs, 0.25)

        def resultant(mode, seed=2):
            cfg = AugmentationConfig(symmetry=mode)
            g = np.random.default_rng(seed)
            out = []
            for _, row in pool.iterrows():
                name, info = draw_symmetry(row.to_dict(), pool, cfg, g)
                vy, vx = symmetry_velocity(row["vy"], row["vx"], name)
                out.append(np.arctan2(vy, vx))
            out = np.array(out)
            return abs(np.mean(np.exp(1j * out))), np.angle(np.mean(np.exp(1j * out)))
        r0 = abs(np.mean(np.exp(1j * dirs)))
        r_auto, m_auto = resultant("auto")
        r_cover, _ = resultant("cover")
        r_all, _ = resultant("all")
        assert r_all < 0.2                                            # every symmetry: flattened
        assert r_cover < r0 - 0.15                                    # coverage rule: flattened too
        assert abs(r_auto - r0) < 0.08 and abs(m_auto - 0.4) < 0.15  # density ratio: kept

    def test_draw_modes_share_the_stream_and_record(self):
        from rainforge_core.generation.augment import draw_symmetry
        pool = self._pool(np.deg2rad([0, 5, -5, 10]), 0.2)
        geom = {"vy": 0.0, "vx": 1.0, "track_cells": 20.0, "direction": 0.0, "direction_sigma": 0.1,
                "axis": 0.0, "axis_sigma": np.pi}
        for mode in ("auto", "cover", "all", "off"):
            name, info = draw_symmetry(geom, pool, AugmentationConfig(symmetry=mode), np.random.default_rng(3))
            assert name in SYMMETRIES and info["symmetry"] == name and "n_admissible_symmetries" in info
            if mode == "off":
                assert name == "identity"
            if mode == "auto":
                assert {"symmetry_proposed", "symmetry_ratio", "symmetry_accepted"} <= set(info)
                assert name in (info["symmetry_proposed"], "identity")
        with pytest.raises(Exception):
            draw_symmetry(geom, pool, AugmentationConfig(symmetry="x"), np.random.default_rng(0))
