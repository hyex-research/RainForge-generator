"""Tests of the second diversity round: cycle draw, farthest-point design sets,
transposition without a radius (uniform placement, climatology multiplier)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from rainforge_core.generation import (
    ClimatologyMask, DesignStormConfig, TokenInstantiator, TranspositionConfig,
    build_climatology_mask_from_record, candidate_shifts, domain_diagonal_km,
    instantiate_event_with_transform, order_by_dissimilarity, sample_shift, shift_2d, shift_field,
    shift_radius_km, synthesize_design_storms,
)
from rainforge_core.generation.design import pattern_correlation_matrix, peak_depth_map
from rainforge_core.generation.transpose import _fill_volume_table, _footprint_logc, _retained_fraction
from rainforge_core.models import ModelConfig, fit_semi_markov, sample_event_sequence
from rainforge_core.retrieval import (
    RetrievalConfig, TailConfig, build_retrieval_index, build_tail_pool, build_token,
    select_tail_analog,
)

FEATURES = ["duration_hours", "total_volume", "peak_intensity", "mean_intensity", "wet_area_mean"]


# ── candidate scan ─────────────────────────────────────────────────────────
def _brute_force(acc, mask, radius_km, cfg):
    """The earlier per-candidate loop, kept here as the reference."""
    ny, nx = acc.shape
    ky, kx = mask.cell_km
    yy, xx = np.indices(acc.shape)
    tot = acc.sum()
    cy, cx = int(round((yy * acc).sum() / tot)), int(round((xx * acc).sum() / tot))
    base_fp = _footprint_logc(acc, mask.log_c, 0, 0)
    my = int(np.floor(radius_km / ky + 1e-9)); mx = int(np.floor(radius_km / kx + 1e-9))
    rows = {}
    for dy in range(-my, my + 1):
        for dx in range(-mx, mx + 1):
            km = float(np.hypot(dy * ky, dx * kx))
            if km > radius_km + 1e-9:
                continue
            ay, ax = cy + dy, cx + dx
            inside = 0 <= ay < ny and 0 <= ax < nx
            retained = _retained_fraction(acc, dy, dx)
            if cfg.anchor == "footprint":
                v = _footprint_logc(acc, mask.log_c, dy, dx)
                dlogc = (v - base_fp) if np.isfinite(v) else float("inf")
            else:
                dlogc = (mask.log_c[ay, ax] - mask.log_c[cy, cx]) if inside else float("inf")
            clim_ok = abs(dlogc) <= cfg.climatology_tolerance if cfg.climatology == "tolerance" else True
            # fill side, computed with the real fill
            out = shift_field(xr.DataArray(acc[None], dims=["time", "y", "x"]), dy, dx, fill=cfg.fill).values[0]
            kept = retained * acc.sum()
            fab = (out.sum() - kept) / out.sum() if out.sum() > 0 else 0.0
            allowed = (dy == 0 and dx == 0) or (inside and clim_ok and retained >= cfg.min_retained_volume
                                                and fab <= 1 - cfg.min_retained_volume + 1e-12)
            rows[(dy, dx)] = (km, retained, dlogc, allowed, fab)
    return rows


class TestVectorizedScan:
    @pytest.mark.parametrize("anchor", ["centroid", "footprint"])
    @pytest.mark.parametrize("clim", ["tolerance", "multiplier"])
    def test_matches_brute_force(self, anchor, clim):
        rng = np.random.default_rng(3)
        ny, nx = 14, 11
        acc = rng.gamma(1.5, 1.0, (ny, nx)) * (rng.uniform(size=(ny, nx)) < 0.6)
        acc[5:9, 3:7] += 20.0
        mask = ClimatologyMask(log_c=rng.normal(0, 0.3, (ny, nx)), source="t", smoothing=0.0,
                               n_fields=1, cell_km=(9.0, 6.0))
        cfg = TranspositionConfig(climatology=clim, anchor=anchor, min_retained_volume=0.7,
                                  climatology_tolerance=0.25)
        got = {(r["dy"], r["dx"]): r for r in candidate_shifts(acc, mask, 60.0, cfg)}
        ref = _brute_force(acc, mask, 60.0, cfg)
        assert set(got) == set(ref)
        for key, (km, ret, dl, ok, fab) in ref.items():
            g = got[key]
            assert g["km"] == pytest.approx(km)
            assert g["retained"] == pytest.approx(ret, abs=1e-12)
            assert g["fabricated"] == pytest.approx(fab, abs=1e-9)
            if np.isfinite(dl):
                assert g["dlogc"] == pytest.approx(dl, abs=1e-9)
            else:
                assert not np.isfinite(g["dlogc"])
            assert g["allowed"] == ok, key

    def test_domain_mode_scans_the_whole_domain(self):
        mask = ClimatologyMask(log_c=np.zeros((10, 8)), source="flat", smoothing=0.0, n_fields=1,
                               cell_km=(10.0, 10.0))
        acc = np.zeros((10, 8)); acc[4:6, 3:5] = 1.0
        cfg = TranspositionConfig()                       # domain, uniform, multiplier
        assert cfg.radius_mode == "domain" and cfg.placement == "uniform" and cfg.climatology == "multiplier"
        r, _ = shift_radius_km(acc, mask.cell_km, cfg, tail=True)
        assert r == pytest.approx(domain_diagonal_km((10, 8), (10.0, 10.0)))
        rows = candidate_shifts(acc, mask, r, cfg)
        assert max(abs(q["dy"]) for q in rows) == 10 and max(abs(q["dx"]) for q in rows) == 8
        allowed = [q for q in rows if q["allowed"]]
        # a 2 x 2 storm with floor 0.85 must keep all four cells, and the mirrored
        # fill must not copy it: it can go to one cell short of where its mirror
        # would appear in the strip (rows 4-5 -> dy in [-3, 3]; cols 3-4 -> dx in [-2, 2])
        assert all(q["retained"] == 1.0 and q["fabricated"] == 0.0 for q in allowed)
        assert max(q["dy"] for q in allowed) == 3 and min(q["dy"] for q in allowed) == -3
        assert max(q["dx"] for q in allowed) == 2 and min(q["dx"] for q in allowed) == -2
        # with a dry fill only the edge limits it
        rows0 = [q for q in candidate_shifts(acc, mask, r, TranspositionConfig(fill="zero")) if q["allowed"]]
        assert max(q["dy"] for q in rows0) == 4 and min(q["dy"] for q in rows0) == -4
        assert max(q["dx"] for q in rows0) == 3 and min(q["dx"] for q in rows0) == -3


class TestFillSide:
    @pytest.mark.parametrize("fill", ["zero", "reflect", "edge"])
    def test_fill_volume_matches_shift_field(self, fill):
        rng = np.random.default_rng(11)
        ny, nx = 13, 10
        acc = rng.gamma(1.0, 1.0, (ny, nx)) * (rng.uniform(size=(ny, nx)) < 0.7)
        da = xr.DataArray(acc[None], dims=["time", "y", "x"])
        DY, DX = np.meshgrid(np.arange(-ny + 1, ny), np.arange(-nx + 1, nx), indexing="ij")
        table = _fill_volume_table(acc, DY, DX, fill)
        for dy, dx in [(0, 0), (1, 0), (0, -2), (3, 2), (-4, 5), (ny - 1, 0), (0, -(nx - 1)), (-6, -3), (7, -8)]:
            out = shift_field(da, dy, dx, fill=fill).values[0]
            kept = _retained_fraction(acc, dy, dx) * acc.sum()
            ref = out.sum() - kept
            got = table[dy + ny - 1, dx + nx - 1]
            assert got == pytest.approx(ref, abs=1e-9), (fill, dy, dx)

    def test_compact_storm_cannot_be_shifted_onto_its_mirror(self):
        mask = ClimatologyMask(log_c=np.zeros((40, 40)), source="flat", smoothing=0.0, n_fields=1,
                               cell_km=(10.0, 10.0))
        acc = np.zeros((40, 40)); acc[3:9, 17:23] = 1.0          # compact storm near the top edge
        cfg = TranspositionConfig(min_retained_volume=0.85, fill="reflect")
        rows = {(q["dy"], q["dx"]): q for q in candidate_shifts(acc, mask, 1e3, cfg)}
        # moving it down by 10 cells keeps all of it, but mirrors it into the vacated strip
        q = rows[(10, 0)]
        assert q["retained"] == 1.0 and q["fabricated"] > 0.15 and not q["allowed"]
        # a dry fill admits the same shift
        rows0 = {(q["dy"], q["dx"]): q for q in candidate_shifts(acc, mask, 1e3,
                                                                   TranspositionConfig(fill="zero"))}
        assert rows0[(10, 0)]["allowed"] and rows0[(10, 0)]["fabricated"] == 0.0
        # moving sideways by 10 mirrors nothing (dry columns next to the edge)
        assert rows[(0, 10)]["fabricated"] == 0.0 and rows[(0, 10)]["allowed"]
        # the record carries the share
        dy, dx, info = sample_shift(acc, mask, 1e3, np.random.default_rng(0), cfg)
        assert "shift_fabricated" in info and info["shift_fabricated"] <= 0.15 + 1e-12


class TestPlacement:
    def test_uniform_over_admissible_set_and_reach(self):
        mask = ClimatologyMask(log_c=np.zeros((12, 12)), source="flat", smoothing=0.0, n_fields=1,
                               cell_km=(10.0, 10.0))
        acc = np.zeros((12, 12)); acc[5:7, 5:7] = 1.0
        cfg = TranspositionConfig(min_retained_volume=0.85)
        r, _ = shift_radius_km(acc, mask.cell_km, cfg, tail=True)
        allowed = {(q["dy"], q["dx"]) for q in candidate_shifts(acc, mask, r, cfg) if q["allowed"]}
        rng = np.random.default_rng(0)
        draws = [sample_shift(acc, mask, r, rng, cfg) for _ in range(6000)]
        seen = {}
        for dy, dx, info in draws:
            seen[(dy, dx)] = seen.get((dy, dx), 0) + 1
            assert info["shift_placement"] == "uniform"
            assert info["shift_reach_km"] == pytest.approx(max(np.hypot(a * 10, b * 10) for a, b in allowed))
        assert set(seen) == allowed
        counts = np.array(list(seen.values()))
        expected = 6000 / len(allowed)
        assert counts.min() > 0.5 * expected and counts.max() < 1.6 * expected   # flat, not kernel-peaked
        assert draws[0][2]["shift_n_allowed"] == len(allowed)

    def test_kernel_prefers_small_shifts(self):
        mask = ClimatologyMask(log_c=np.zeros((12, 12)), source="flat", smoothing=0.0, n_fields=1,
                               cell_km=(10.0, 10.0))
        acc = np.zeros((12, 12)); acc[5:7, 5:7] = 1.0
        rng = np.random.default_rng(0)
        uni = [sample_shift(acc, mask, 40.0, rng, TranspositionConfig(placement="uniform"))[2]["shift_km"]
               for _ in range(2000)]
        ker = [sample_shift(acc, mask, 40.0, rng, TranspositionConfig(placement="kernel"))[2]["shift_km"]
               for _ in range(2000)]
        assert np.mean(ker) < np.mean(uni)

    def test_unknown_placement_raises(self):
        mask = ClimatologyMask(log_c=np.zeros((6, 6)), source="flat", smoothing=0.0, n_fields=1)
        acc = np.zeros((6, 6)); acc[2, 2] = 1.0
        with pytest.raises(Exception):
            sample_shift(acc, mask, 3.0, np.random.default_rng(0), TranspositionConfig(placement="x"))


class TestMultiplier:
    def test_shift_2d_convention_matches_shift_field(self):
        a = np.arange(30, dtype=float).reshape(5, 6)
        da = xr.DataArray(a[None], dims=["time", "y", "x"])
        for dy, dx in [(1, 0), (-2, 1), (0, -3), (2, 2)]:
            for mode in ["edge", "reflect"]:
                assert np.array_equal(shift_2d(a, dy, dx, mode), shift_field(da, dy, dx, fill=mode).values[0])
        assert shift_2d(a, 0, 0) is a

    def test_multiplier_is_ratio_of_climatology(self):
        log_c = np.linspace(0, 1, 8)[None, :] * np.ones((7, 1))      # C increases eastward
        mask = ClimatologyMask(log_c=log_c, source="t", smoothing=0.0, n_fields=1)
        m = mask.multiplier(0, 2)
        # interior: C(x) / C(x - 2) = exp(2/7)
        assert np.allclose(m[:, 2:], np.exp(2 / 7))
        # the strip's source is outside: clamped to the edge value -> C(x)/C(0)
        assert np.allclose(m[:, 0], 1.0) and np.allclose(m[:, 1], np.exp(1 / 7))
        assert np.array_equal(mask.multiplier(0, 0), np.ones((7, 8)))
        west = mask.multiplier(0, -2)
        assert np.allclose(west[:, :-2], np.exp(-2 / 7))

    def test_instantiate_applies_multiplier_then_factor(self, tmp_path):
        hours, ny, nx = 6, 3, 4
        times = np.arange(hours).astype("timedelta64[h]") + np.datetime64("2020-06-01")
        da = xr.DataArray(np.full((hours, ny, nx), 5.0, dtype="float32"), dims=["time", "y", "x"],
                          coords={"time": times, "y": np.arange(ny, dtype=float),
                                  "x": np.arange(nx, dtype=float)}, name="precip")
        p = str(tmp_path / "event_0000.zarr")
        da.to_dataset(name="precip").to_zarr(p, mode="w", consolidated=False)
        log_c = np.log(np.array([[1.0, 2.0, 4.0, 8.0]] * ny))
        mask = ClimatologyMask(log_c=log_c, source="t", smoothing=0.0, n_fields=1)
        out, info = instantiate_event_with_transform(0, {0: p}, shift=(0, 1), shift_fill="zero",
                                                     shift_multiplier=mask.multiplier)
        assert info["shift_multiplier_max"] == pytest.approx(2.0)
        assert info["shift_multiplier_min"] == pytest.approx(1.0)
        # the storm moved one cell east onto a climatology twice as wet: every kept cell doubled
        assert np.allclose(out.values[:, :, 1:], 10.0) and np.all(out.values[:, :, 0] == 0.0)
        # with a magnitude target the factor comes after the multiplier
        out2, info2 = instantiate_event_with_transform(0, {0: p}, shift=(0, 1), shift_fill="zero",
                                                       shift_multiplier=mask.multiplier,
                                                       target_peak24=30.0, intensity_bounds=(0.1, 10.0))
        assert float(out2.mean(dim=["y", "x"]).sum()) == pytest.approx(30.0)
        with pytest.raises(Exception):
            instantiate_event_with_transform(0, {0: p}, shift=(0, 1),
                                             shift_multiplier=lambda dy, dx: np.ones((2, 2)))


# ── cycle draw ─────────────────────────────────────────────────────────────
def _pool_and_token(mini_project, k=4):
    cat = mini_project["catalog"]
    pool = build_tail_pool(cat, TailConfig(threshold_quantile=0.5, k=k, min_pool=2,
                                           max_duration_ratio=None, max_distance=1e9))
    row = pool.members.iloc[0]
    tok = build_token(row, cat, tuple(f for f in FEATURES if f != "duration_hours"))
    return pool, tok, int(row["event_id"])


class TestCycleDraw:
    def test_neighbourhood_is_exhausted_before_reuse(self, mini_project):
        pool, tok, self_id = _pool_and_token(mini_project)
        used: dict = {}
        picks, counts, fresh = [], [], []
        for i in range(3 * pool.config.k + 1):
            row, info = select_tail_analog(tok, pool, np.random.default_rng(i), exclude_event_id=self_id,
                                           used=used)
            picks.append(int(row["event_id"])); counts.append(info["tail_use_count"])
            fresh.append(info["tail_n_fresh"])
        n = info["tail_n_candidates"]
        assert n >= 2
        for c in range(3):
            block = picks[c * n:(c + 1) * n]
            assert len(set(block)) == len(block), block          # no reuse within a cycle
            assert set(block) == set(picks[:n])                  # same neighbourhood every cycle
            assert all(k == c for k in counts[c * n:(c + 1) * n])   # c-th pass: every pick used c times
            assert fresh[c * n:(c + 1) * n] == list(range(n, 0, -1))   # fresh set shrinks within a pass
        assert self_id not in picks
        counts_now = sorted(used.values())
        assert counts_now == [3] * (n - 1) + [4]                 # 3 full passes plus one pick

    def test_least_used_first_across_overlapping_neighbourhoods(self, mini_project):
        pool, tok, self_id = _pool_and_token(mini_project)
        used = {int(e): 2 for e in pool.members["event_id"]}      # everything used twice ...
        fresh_id = int(pool.members["event_id"].iloc[-1])
        used[fresh_id] = 1                                        # ... but one storm only once
        row, info = select_tail_analog(tok, pool, np.random.default_rng(0), exclude_event_id=self_id,
                                       used=used)
        ids = set(pool.members["event_id"].astype(int))
        if fresh_id != self_id and info["tail_n_candidates"] == len(ids) - 1:
            assert int(row["event_id"]) == fresh_id and info["tail_n_fresh"] == 1
            assert info["tail_use_count"] == 1 and used[fresh_id] == 2

    def test_first_draw_equals_independent_draw(self, mini_project):
        pool, tok, self_id = _pool_and_token(mini_project)
        a, ia = select_tail_analog(tok, pool, np.random.default_rng(7), exclude_event_id=self_id)
        b, ib = select_tail_analog(tok, pool, np.random.default_rng(7), exclude_event_id=self_id, used={})
        assert int(a["event_id"]) == int(b["event_id"])
        assert ia["tail_weight"] == ib["tail_weight"] and ib["tail_n_fresh"] == ib["tail_n_candidates"]
        assert "tail_n_fresh" in ia and ia["tail_use_count"] == 0 and ib["tail_use_count"] == 0

    def test_instantiator_state_is_per_member_and_resettable(self, mini_project):
        cat, paths = mini_project["catalog"], mini_project["event_paths"]
        model = fit_semi_markov(cat, ModelConfig(condition_on="season", couple_event_attrs=True))
        index = build_retrieval_index(cat, RetrievalConfig(features=FEATURES, month_window=3))
        seq = sample_event_sequence(model, "2011-01-01", "2011-06-01", seed=0)
        cfg = TailConfig(threshold_quantile=0.6, k=5, min_pool=2, max_duration_ratio=None)
        assert cfg.draw == "cycle"
        inst = TokenInstantiator(cat, index, paths, top_k=5, tail_config=cfg)
        assert inst.summary()["tail_rule"]["draw"] == "cycle"

        def run(seed):
            return [inst.instantiate(r, seed=seed)[1] for _, r in seq.iterrows()]
        first = run(3)
        again = run(3)                      # state carried over: not a replay
        inst.reset_member(3)
        fresh = run(3)                      # after the reset: exact replay of the first pass
        ids = lambda recs: [r["event_id"] for r in recs if r["tail"]]
        assert len(ids(first)) >= 2
        assert ids(first) == ids(fresh)
        assert set(inst._used) == {3}
        inst.reset_member()
        assert inst._used == {}
        # independent mode has no state
        inst2 = TokenInstantiator(cat, index, paths, top_k=5,
                                  tail_config=TailConfig(threshold_quantile=0.6, k=5, min_pool=2,
                                                         max_duration_ratio=None, draw="independent"))
        run2 = [inst2.instantiate(r, seed=3)[1] for _, r in seq.iterrows()]
        assert inst2._used == {}
        assert ids(run2)[0] == ids(first)[0]           # first large token: same pick in both modes
        assert all(r["tail_n_fresh"] == r["tail_n_candidates"] for r in run2 if r["tail"])


# ── farthest-point design sets ─────────────────────────────────────────────
class TestFarthestPoint:
    def test_order_properties(self):
        rng = np.random.default_rng(0)
        base = rng.normal(size=(9, 9))
        maps = [base, -base, base + 0.05 * rng.normal(size=(9, 9)), rng.normal(size=(9, 9)),
                np.ones((9, 9))]
        order = order_by_dissimilarity(maps, start=0)
        assert sorted(order) == list(range(5)) and order[0] == 0
        assert order[1] == 1                                  # anti-correlated map is farthest
        assert order[-1] == 2                                 # the near-copy comes last
        C = pattern_correlation_matrix(maps)
        assert C[0, 1] == pytest.approx(-1.0) and abs(C[0, 4]) == 0.0
        assert order_by_dissimilarity([], 0) == []
        with pytest.raises(Exception):
            order_by_dissimilarity(maps, start=9)
        # deterministic tie-break: identical maps keep index order
        same = [np.ones((3, 3)) * k for k in (1, 2, 3)]
        assert order_by_dissimilarity(same, 0) == [0, 1, 2]

    def test_peak_depth_map(self):
        nt = 40
        v = np.zeros((nt, 2, 2)); v[10:34] = 1.0; v[20, 0, 0] = 5.0
        da = xr.DataArray(v, dims=["time", "y", "x"])
        d = peak_depth_map(da)
        assert d.shape == (2, 2) and float(d.sum()) == pytest.approx(v[10:34].sum())
        assert np.array_equal(peak_depth_map(da.isel(time=slice(0, 12))), v[:12].sum(axis=0))

    def test_design_set_is_distinct_by_construction(self, mini_project):
        cat, paths = mini_project["catalog"], mini_project["event_paths"]
        pool = build_tail_pool(cat, TailConfig(threshold_quantile=0.5))
        rl = float(pool.members["peak24_areal"].median()) * 1.1
        cfg = DesignStormConfig(n_templates=4, max_scale=3.0, max_peak_cell_ratio=None, seed=1)
        assert cfg.selection == "farthest"
        recs, maps, summ = synthesize_design_storms(pool, paths, rl, cfg)
        assert summ["selection"] == "farthest" and summ["n_eligible"] >= 4
        assert summ["n_distinct_sources"] == 4 and summ["n_repeats"] == 0
        assert -1.0 <= summ["pattern_corr_max"] <= 1.0 and "pattern_corr_median" in summ
        elig = pool.members[pool.members["peak24_areal"] >= rl / 3.0]
        assert recs[0]["event_id"] == int(elig.sort_values("peak24_areal").iloc[-1]["event_id"])
        # same inputs -> same set (no randomness in the selection)
        recs2, _, _ = synthesize_design_storms(pool, paths, rl, DesignStormConfig(
            n_templates=4, max_scale=3.0, max_peak_cell_ratio=None, seed=99))
        assert [r["event_id"] for r in recs2] == [r["event_id"] for r in recs]
        # more templates than eligible: the order repeats and the repeats are counted
        big = DesignStormConfig(n_templates=2 * summ["n_eligible"] + 1, max_scale=3.0,
                                max_peak_cell_ratio=None)
        recs3, _, s3 = synthesize_design_storms(pool, paths, rl, big)
        assert s3["n_distinct_sources"] == s3["n_eligible"]
        assert s3["n_repeats"] == big.n_templates - s3["n_eligible"]
        ids3 = [r["event_id"] for r in recs3]
        assert ids3[:s3["n_eligible"]] == ids3[s3["n_eligible"]:2 * s3["n_eligible"]]
        # the random rule is still there
        recs4, _, s4 = synthesize_design_storms(pool, paths, rl, DesignStormConfig(
            n_templates=4, max_scale=3.0, max_peak_cell_ratio=None, selection="random", seed=1))
        assert s4["selection"] == "random" and "pattern_corr_max" not in s4

    def test_design_with_default_transposition_applies_multiplier(self, mini_project):
        cat, paths = mini_project["catalog"], mini_project["event_paths"]
        pool = build_tail_pool(cat, TailConfig(threshold_quantile=0.6))
        mask = build_climatology_mask_from_record(mini_project["record"])
        rl = float(pool.members["peak24_areal"].median())
        recs, _, summ = synthesize_design_storms(
            pool, paths, rl, DesignStormConfig(n_templates=6, max_peak_cell_ratio=None, seed=1),
            transposition=TranspositionConfig(mode="tail"), mask=mask)
        moved = [r for r in recs if r["shift_dy"] or r["shift_dx"]]
        assert moved, "with the whole domain admissible some template must move"
        for r in recs:
            assert r["achieved_areal"] == pytest.approx(rl, rel=1e-6)
            assert r["shift_retained"] >= 0.85 - 1e-9
            assert r["shift_reach_km"] >= r["shift_km"]
        assert all("shift_multiplier_max" in r for r in moved)
