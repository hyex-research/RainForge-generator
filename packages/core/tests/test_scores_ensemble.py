"""Tests for skill scores, ensemble evaluation, diurnal & intensity additions."""

from __future__ import annotations

import numpy as np
import pandas as pd
import xarray as xr

from rainforge_core.evaluation import (
    centroid_displacement,
    compute_ensemble_metrics,
    compute_skill_scores,
    curve_rmse,
    decorrelation_length,
    distribution_distance,
    duration_maxima,
    intensity_quantiles,
    pbias,
    radial_power_spectrum,
    temporal_increment,
    variogram,
    wet_patch_sizes,
)
from rainforge_core.evaluation.scores import _diurnal_occurrence
from rainforge_core.generation.instantiate import _intensity_scale
from rainforge_core.models import ModelConfig, fit_semi_markov, sample_event_sequence


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _cube(nt=24 * 40, ny=4, nx=5, seed=0, diurnal_peak=None, scale=1.0):
    """Synthetic precip cube with optional diurnal occurrence preference."""
    rng = np.random.default_rng(seed)
    times = np.arange(nt, dtype="timedelta64[1h]") + np.datetime64("2001-01-01")
    data = np.zeros((nt, ny, nx), dtype="float32")
    for t in range(nt):
        hour = t % 24
        p_wet = 0.1
        if diurnal_peak is not None:
            # concentrate wetness around a preferred hour
            p_wet = 0.05 + 0.5 * np.exp(-((hour - diurnal_peak) ** 2) / (2 * 3.0 ** 2))
        if rng.random() < p_wet:
            data[t] = (rng.uniform(0.5, 6.0, size=(ny, nx)) * scale).astype("float32")
    return xr.DataArray(
        data, dims=["time", "y", "x"],
        coords={"time": times, "y": np.arange(ny, dtype=float), "x": np.arange(nx, dtype=float)},
        name="precip",
    )


def _typed_catalog(n=60, seed=3):
    """Event catalog with start_hour + mean_intensity columns."""
    rng = np.random.default_rng(seed)
    rows = []
    cursor = np.datetime64("2001-01-01")
    for eid in range(n):
        gap = int(rng.integers(2, 40))
        cursor = cursor + np.timedelta64(gap, "h")
        dur = int(rng.integers(3, 24))
        start = cursor
        end = start + np.timedelta64(dur, "h")
        ts = pd.Timestamp(start)
        rows.append({
            "event_id": eid,
            "event_type": f"type_{eid % 3}",
            "start_time": str(start),
            "end_time": str(end),
            "duration_hours": dur,
            "month": ts.month,
            "start_hour": ts.hour,
            "mean_intensity": float(rng.uniform(0.5, 5.0)),
            "total_volume": float(rng.uniform(5, 200)),
            "peak_intensity": float(rng.uniform(2, 12)),
            "wet_area_mean": float(rng.uniform(0.1, 0.9)),
        })
        cursor = end
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Distance metrics
# ---------------------------------------------------------------------------

class TestDistanceMetrics:
    def test_identical_distributions_zero_distance(self):
        x = np.linspace(0, 10, 500)
        d = distribution_distance(x, x)
        assert d["ks"] == 0.0
        assert d["wasserstein"] == 0.0

    def test_shifted_distribution_positive(self):
        x = np.linspace(0, 10, 500)
        d = distribution_distance(x, x + 5)
        assert d["ks"] > 0
        assert d["wasserstein"] > 0

    def test_empty_returns_none(self):
        d = distribution_distance([], [1, 2, 3])
        assert d["ks"] is None and d["n_obs"] == 0

    def test_pbias_sign_and_zero(self):
        assert pbias(10, 12) == 20.0
        assert pbias(10, 8) == -20.0
        assert pbias(0, 5) is None

    def test_curve_rmse_basic(self):
        r = curve_rmse([1, 2, 3], [1, 2, 3])
        assert r["rmse"] == 0.0
        r2 = curve_rmse([1, 2, 3], [2, 3, 4])
        assert abs(r2["rmse"] - 1.0) < 1e-9

    def test_curve_rmse_handles_none(self):
        r = curve_rmse([1, None, 3], [1, 2, None])
        assert r["n"] == 1  # only first position overlaps


# ---------------------------------------------------------------------------
# Skill scores end-to-end
# ---------------------------------------------------------------------------

class TestSkillScores:
    def test_scores_structure(self):
        obs = _cube(seed=1)
        sim = _cube(seed=2)
        s = compute_skill_scores(obs, sim, threshold=0.1)
        assert "wet_fraction" in s and "pbias_pct" in s["wet_fraction"]
        assert "hourly_intensity" in s and "ks" in s["hourly_intensity"]
        assert "diurnal_occurrence_rmse" in s

    def test_length_robust(self):
        """Scores work when obs and sim differ in length."""
        obs = _cube(nt=24 * 200, seed=1)
        sim = _cube(nt=24 * 30, seed=2)
        s = compute_skill_scores(obs, sim, threshold=0.1)
        assert s["wet_fraction"]["pbias_pct"] is not None


# ---------------------------------------------------------------------------
# Ensemble
# ---------------------------------------------------------------------------

class TestEnsemble:
    def test_ensemble_bands(self):
        obs = _cube(nt=24 * 365 * 2, seed=0)  # 2 "years"
        sims = [_cube(nt=24 * 60, seed=10 + i) for i in range(5)]
        rep = compute_ensemble_metrics(obs, sims, threshold=0.1, acf_max_lag=12)
        assert rep["n_members"] == 5
        wf = rep["distribution"]["wet_fraction"]
        assert wf["sim_band"]["lo"] <= wf["sim_band"]["mean"] <= wf["sim_band"]["hi"]
        # diurnal curve present with 24 points
        assert len(rep["distribution"]["diurnal_occurrence"]["obs"]) == 24
        assert "scores" in rep

    def test_ensemble_event_counts_per_year(self):
        obs = _cube(nt=24 * 365 * 2, seed=0)
        cat = _typed_catalog(n=80)
        sims = [_cube(nt=24 * 60, seed=20 + i) for i in range(4)]
        sim_cats = [_typed_catalog(n=30, seed=100 + i) for i in range(4)]
        rep = compute_ensemble_metrics(
            obs, sims, threshold=0.1, acf_max_lag=12,
            obs_catalog=cat, sim_catalogs=sim_cats,
        )
        ec = rep["event"]["event_count"]
        assert ec["sim_band"]["mean"] is not None
        assert ec["obs_total"] == 80


# ---------------------------------------------------------------------------
# Diurnal conditioning in the sampler
# ---------------------------------------------------------------------------

class TestDiurnalConditioning:
    def test_start_hour_distributions_fitted(self):
        cat = _typed_catalog()
        model = fit_semi_markov(cat)
        assert model.start_hour_distributions  # non-empty
        assert model.intensity_distributions

    def test_sampling_emits_intensity(self):
        cat = _typed_catalog()
        model = fit_semi_markov(cat)
        seq = sample_event_sequence(model, "2025-01-01", "2025-04-01", seed=1)
        assert "mean_intensity" in seq.columns
        assert seq["mean_intensity"].notna().all()

    def test_diurnal_shifts_start_hours(self):
        """With a strongly peaked start-hour catalog, sampled onsets cluster."""
        cat = _typed_catalog(n=120)
        # Force all events to start at hour 15
        cat["start_hour"] = 15
        model = fit_semi_markov(cat)
        seq = sample_event_sequence(model, "2025-01-01", "2025-12-31", seed=2)
        hours = pd.to_datetime(seq["start_time"]).dt.hour
        # Most onsets should land on (or very near) the preferred hour
        assert (hours == 15).mean() > 0.5

    def test_diurnal_off_when_disabled(self):
        cat = _typed_catalog()
        model = fit_semi_markov(cat, ModelConfig(condition_start_hour=False))
        assert model.start_hour_distributions == {}

    def test_monotonic_starts_preserved(self):
        cat = _typed_catalog(n=120)
        cat["start_hour"] = 8
        model = fit_semi_markov(cat)
        seq = sample_event_sequence(model, "2025-01-01", "2025-06-01", seed=4)
        starts = pd.to_datetime(seq["start_time"])
        assert starts.is_monotonic_increasing


# ---------------------------------------------------------------------------
# Intensity scaling cap
# ---------------------------------------------------------------------------

class TestExtremes:
    def test_annual_maxima_shapes(self):
        from rainforge_core.evaluation import annual_maxima
        da = _cube(nt=24 * 365 * 3, seed=1)   # 3 "years"
        am_areal = annual_maxima(da, durations=(1, 6, 24), areal=True)
        assert set(am_areal) == {1, 6, 24}
        assert len(am_areal[1]) == 3                     # one per year (areal)
        am_cell = annual_maxima(da, durations=(1, 24), areal=False)
        assert len(am_cell[1]) == 3 * 4 * 5              # year * cells
        # longer accumulation windows yield larger maxima
        assert am_areal[24].mean() >= am_areal[1].mean()

    def test_gev_return_levels_monotone(self):
        from rainforge_core.evaluation import gev_return_levels
        rng = np.random.default_rng(0)
        maxima = rng.gumbel(loc=10, scale=3, size=200)
        rl = gev_return_levels(maxima, return_periods=(2, 10, 100))
        assert rl[2] < rl[10] < rl[100]                  # longer return -> higher level
        assert rl["params"] is not None

    def test_fit_gev_is_at_a_likelihood_optimum(self):
        from scipy.stats import genextreme
        from rainforge_core.evaluation import fit_gev
        x = genextreme.rvs(-0.1, loc=40, scale=12, size=20000, random_state=3)
        p = fit_gev(x)
        ll = genextreme.logpdf(x, *p).sum()
        assert ll >= genextreme.logpdf(x, *genextreme.fit(x)).sum() - 1e-6
        # one more warm refit gains (almost) nothing: the fit has converged
        q = genextreme.fit(x, p[0], loc=p[1], scale=p[2])
        assert genextreme.logpdf(x, *q).sum() - ll < 1e-6 * abs(ll)
        assert abs(p[0] - (-0.1)) < 0.05 and abs(p[1] - 40) < 1 and abs(p[2] - 12) < 1

    def test_return_levels_robust_to_degenerate(self):
        from rainforge_core.evaluation import gev_return_levels
        rl = gev_return_levels([5.0, 5.0, 5.0], return_periods=(2, 10))
        assert np.isnan(rl[2])                           # too few / constant -> NaN, no crash


class TestFieldMetrics:
    def test_power_spectrum_shape_and_normalized(self):
        da = _cube(seed=1)
        ps = radial_power_spectrum(da, threshold=0.1, n_bins=8)
        assert len(ps["wavenumber"]) == 8 and len(ps["power"]) == 8
        s = sum(p for p in ps["power"] if p is not None)
        assert abs(s - 1.0) < 1e-6  # normalized spectral shape

    def test_variogram(self):
        da = _cube(seed=2)
        vg = variogram(da)
        assert len(vg["distance_km"]) == len(vg["semivariance"])
        assert any(v is not None for v in vg["semivariance"])

    def test_wet_patch_sizes(self):
        da = _cube(seed=3)
        sizes = wet_patch_sizes(da, threshold=0.1)
        assert sizes.ndim == 1
        assert (sizes >= 1).all()

    def test_decorrelation_length_type(self):
        da = _cube(seed=4)
        dl = decorrelation_length(da)
        assert dl is None or dl >= 0

    def test_centroid_displacement(self):
        da = _cube(seed=5, diurnal_peak=12)
        disp = centroid_displacement(da, threshold=0.1)
        assert disp.ndim == 1
        assert np.isfinite(disp).all() and (disp >= 0).all()

    def test_temporal_increment_length(self):
        da = _cube(nt=240, seed=6)
        inc = temporal_increment(da)
        assert len(inc) == 240 - 1
        assert (inc >= 0).all()

    def test_intensity_quantiles_monotone(self):
        da = _cube(seed=7)
        iq = intensity_quantiles(da, quantiles=(90, 99, 99.9), threshold=0.1)
        vals = [v for v in iq["values"] if v is not None]
        assert vals == sorted(vals)

    def test_duration_maxima(self):
        da = _cube(nt=24 * 30, seed=8)
        dm = duration_maxima(da, durations=(1, 3, 6, 12, 24))
        assert dm["durations"] == [1, 3, 6, 12, 24]
        assert len(dm["max"]) == 5 and len(dm["q99"]) == 5
        # longer accumulation windows have larger maxima
        assert dm["max"][-1] >= dm["max"][0]

    def test_skill_scores_include_field_metrics(self):
        obs = _cube(nt=24 * 120, seed=1)
        sim = _cube(nt=24 * 30, seed=2)
        s = compute_skill_scores(obs, sim, threshold=0.1)
        for k in ["power_spectrum_rmse", "variogram_rmse", "wet_patch_size",
                  "decorrelation_length", "centroid_displacement",
                  "temporal_increment", "intensity_quantiles", "duration_maxima"]:
            assert k in s

    def test_field_metrics_nan_robust(self):
        """Fully-missing (all-NaN) frames must not poison the metrics."""
        da = _cube(nt=24 * 40, seed=11)
        v = da.values
        v[10:30] = np.nan          # 20 fully-missing hours
        v[100] = np.nan
        da = da.copy(data=v)
        dm = duration_maxima(da)
        assert all(np.isfinite(m) for m in dm["max"])  # not NaN
        vg = variogram(da)
        assert any(s is not None for s in vg["semivariance"])
        ps = radial_power_spectrum(da, threshold=0.1)
        assert any(p is not None for p in ps["power"])
        inc = temporal_increment(da)
        assert np.isfinite(inc).all()

    def test_ensemble_has_new_groups(self):
        obs = _cube(nt=24 * 365 * 2, seed=0)
        sims = [_cube(nt=24 * 60, seed=10 + i) for i in range(4)]
        rep = compute_ensemble_metrics(obs, sims, threshold=0.1, acf_max_lag=12)
        assert "spatial" in rep and "continuity" in rep and "extremes" in rep
        assert "power_spectrum" in rep["spatial"]
        assert "temporal_increment" in rep["continuity"]
        assert "duration_maxima" in rep["extremes"]
        # bands present
        assert rep["spatial"]["power_spectrum"]["sim_band"]["mean"] is not None


class TestIntensityScaleCap:
    def test_cap_limits_amplification(self):
        da = xr.DataArray(
            np.ones((3, 2, 2), dtype="float32") * 0.1,
            dims=["time", "y", "x"],
            coords={"time": np.arange(3), "y": [0, 1], "x": [0, 1]},
        )
        # target mean 100x source -> would be 10.0 without cap; capped at 5x
        scaled = _intensity_scale(da, target_mean=10.0, max_scale=5.0)
        assert abs(float(scaled.mean()) - 0.5) < 1e-6  # 0.1 * 5

    def test_no_cap_when_none(self):
        da = xr.DataArray(
            np.ones((3, 2, 2), dtype="float32") * 0.1,
            dims=["time", "y", "x"],
            coords={"time": np.arange(3), "y": [0, 1], "x": [0, 1]},
        )
        scaled = _intensity_scale(da, target_mean=10.0, max_scale=None)
        assert abs(float(scaled.mean()) - 10.0) < 1e-5


# ---------------------------------------------------------------------------
# Observed-side cache (X7 cost reduction): identical scores with and without it
# ---------------------------------------------------------------------------

def _flatten(x, prefix=""):
    if isinstance(x, dict):
        out = {}
        for k, v in x.items():
            out.update(_flatten(v, f"{prefix}/{k}"))
        return out
    if isinstance(x, (list, tuple)):
        out = {}
        for i, v in enumerate(x):
            out.update(_flatten(v, f"{prefix}[{i}]"))
        return out
    return {prefix: x}


def test_obs_cache_gives_identical_skill_scores():
    obs = _cube(nt=24 * 80, seed=1, diurnal_peak=15)
    sims = [_cube(nt=24 * 30, seed=s, diurnal_peak=14) for s in (2, 3, 4)]
    cache: dict = {}
    for s in sims:
        a = _flatten(compute_skill_scores(obs, s, threshold=0.1, acf_max_lag=24))
        b = _flatten(compute_skill_scores(obs, s, threshold=0.1, acf_max_lag=24, obs_cache=cache))
        assert a.keys() == b.keys()
        for k in a:
            va, vb = a[k], b[k]
            if isinstance(va, float) and np.isnan(va):
                assert isinstance(vb, float) and np.isnan(vb), k
            else:
                assert va == vb, k
    assert len(cache) >= 10                       # the observed side was stored once


def test_obs_cache_keys_include_threshold():
    obs = _cube(nt=24 * 40, seed=5)
    sim = _cube(nt=24 * 20, seed=6)
    cache: dict = {}
    a1 = compute_skill_scores(obs, sim, threshold=0.1, acf_max_lag=12, obs_cache=cache)
    a2 = compute_skill_scores(obs, sim, threshold=1.0, acf_max_lag=12, obs_cache=cache)
    b2 = compute_skill_scores(obs, sim, threshold=1.0, acf_max_lag=12)
    assert _flatten(a2) == _flatten(b2) and _flatten(a1) != _flatten(a2)


def test_presorted_observed_sample_gives_identical_distances():
    """KS and Wasserstein depend only on the sorted samples (ties included)."""
    rng = np.random.default_rng(7)
    o = np.round(rng.lognormal(0, 1.2, 20_000), 1).astype("float32")      # many ties
    s = np.round(rng.lognormal(0.1, 1.1, 3_000), 1).astype("float32")
    assert distribution_distance(o, s) == distribution_distance(np.sort(o), s)


_SPATIAL_SCORES = {"power_spectrum_rmse", "variogram_rmse", "wet_patch_size", "decorrelation_length",
                   "centroid_displacement", "temporal_increment"}


def test_core_skill_scores_equal_full_on_retained_metrics():
    obs = _cube(nt=24 * 60, seed=11, diurnal_peak=15)
    sim = _cube(nt=24 * 30, seed=12, diurnal_peak=14)
    full = compute_skill_scores(obs, sim, threshold=0.1, acf_max_lag=24)
    core = compute_skill_scores(obs, sim, threshold=0.1, acf_max_lag=24, spatial=False)
    assert set(full) - set(core) == _SPATIAL_SCORES
    assert set(core) <= set(full)
    assert _flatten({k: core[k] for k in core}) == _flatten({k: full[k] for k in core})


def test_core_ensemble_metrics_equal_full_on_retained_leaves():
    obs = _cube(nt=24 * 365 * 2, seed=21, diurnal_peak=15)
    sims = [_cube(nt=24 * 120, seed=s, diurnal_peak=14) for s in (22, 23)]
    full = _flatten(compute_ensemble_metrics(obs, sims, threshold=0.1, acf_max_lag=24))
    core_r = compute_ensemble_metrics(obs, sims, threshold=0.1, acf_max_lag=24, spatial=False)
    assert core_r["spatial"] == {} and core_r["continuity"] == {}
    core = _flatten(core_r)
    assert set(core) <= set(full)
    for k, v in core.items():
        fv = full[k]
        assert (v == fv) or (isinstance(v, float) and np.isnan(v) and np.isnan(fv)), k
    spatial_labels = {"power_spectrum_rmse", "variogram_rmse", "wet_patch_size_ks",
                      "decorrelation_length_pbias_pct", "centroid_displacement_ks",
                      "temporal_increment_ks", "temporal_increment_wasserstein"}
    dropped = {k.split("/")[2] for k in set(full) - set(core) if k.startswith("/scores/")}
    assert dropped and dropped <= spatial_labels          # a label is absent when all members are None
    assert not {k.split("/")[2] for k in core if k.startswith("/scores/")} & spatial_labels
    assert all(k.split("/")[1] in ("spatial", "continuity", "scores") for k in set(full) - set(core))
