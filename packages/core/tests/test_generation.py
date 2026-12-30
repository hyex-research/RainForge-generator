"""Tests for rainforge_core.generation module."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from rainforge_core import ValidationError
from rainforge_core.generation import (
    PostprocessConfig,
    instantiate_event,
    postprocess_generated_cube,
    stitch_events,
)
from rainforge_core.generation.instantiate import _intensity_scale, _temporal_resample


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_event_da(
    hours: int = 6,
    ny: int = 3,
    nx: int = 4,
    value: float = 5.0,
    start: str = "2020-06-01",
) -> xr.DataArray:
    """Create a uniform-value event DataArray."""
    times = np.arange(hours, dtype="timedelta64[1h]") + np.datetime64(start)
    data = np.full((hours, ny, nx), value, dtype="float32")
    return xr.DataArray(
        data,
        dims=["time", "y", "x"],
        coords={
            "time": times,
            "y": np.arange(ny, dtype=float),
            "x": np.arange(nx, dtype=float),
        },
        name="precip",
    )


def _save_event_zarr(da: xr.DataArray, path: str) -> None:
    ds = da.to_dataset(name="precip")
    ds.to_zarr(path, mode="w", consolidated=False)


# ---------------------------------------------------------------------------
# Tests: instantiate_event
# ---------------------------------------------------------------------------

class TestInstantiateEvent:
    def test_load_and_return(self, tmp_path):
        da = _make_event_da(hours=8, value=3.0)
        zpath = str(tmp_path / "event_0000.zarr")
        _save_event_zarr(da, zpath)

        result = instantiate_event(0, {0: zpath})
        assert result.shape == (8, 3, 4)
        np.testing.assert_allclose(result.values, 3.0)

    def test_temporal_stretch(self, tmp_path):
        da = _make_event_da(hours=6, value=2.0)
        zpath = str(tmp_path / "ev.zarr")
        _save_event_zarr(da, zpath)

        result = instantiate_event(0, {0: zpath}, target_duration=12)
        assert result.sizes["time"] == 12

    def test_temporal_compress(self, tmp_path):
        da = _make_event_da(hours=12, value=2.0)
        zpath = str(tmp_path / "ev.zarr")
        _save_event_zarr(da, zpath)

        result = instantiate_event(0, {0: zpath}, target_duration=4)
        assert result.sizes["time"] == 4

    def test_intensity_scaling_nonneg(self, tmp_path):
        da = _make_event_da(hours=6, value=4.0)
        zpath = str(tmp_path / "ev.zarr")
        _save_event_zarr(da, zpath)

        result = instantiate_event(0, {0: zpath}, target_mean_intensity=8.0)
        assert float(result.min()) >= 0
        np.testing.assert_allclose(float(result.mean()), 8.0, rtol=0.1)

    def test_missing_event_raises(self):
        with pytest.raises(ValidationError, match="not found"):
            instantiate_event(999, {0: "/nonexistent"})

    def test_identity_transform(self, tmp_path):
        da = _make_event_da(hours=6, value=5.0)
        zpath = str(tmp_path / "ev.zarr")
        _save_event_zarr(da, zpath)

        result = instantiate_event(0, {0: zpath})
        np.testing.assert_array_equal(result.values, da.values)


# ---------------------------------------------------------------------------
# Tests: internal helpers
# ---------------------------------------------------------------------------

class TestTemporalResample:
    def test_same_length(self):
        da = _make_event_da(hours=10)
        out = _temporal_resample(da, 10)
        assert out.sizes["time"] == 10

    def test_double(self):
        da = _make_event_da(hours=5, value=3.0)
        out = _temporal_resample(da, 10)
        assert out.sizes["time"] == 10
        # Nearest-neighbour: all values should still be 3.0
        np.testing.assert_allclose(out.values, 3.0)


class TestIntensityScale:
    def test_scales_correctly(self):
        da = _make_event_da(hours=4, value=2.0)
        out = _intensity_scale(da, 6.0)
        np.testing.assert_allclose(float(out.mean()), 6.0, rtol=0.01)

    def test_zero_source_unchanged(self):
        da = _make_event_da(hours=4, value=0.0)
        out = _intensity_scale(da, 5.0)
        np.testing.assert_allclose(out.values, 0.0)

    def test_none_target_unchanged(self):
        da = _make_event_da(hours=4, value=3.0)
        out = _intensity_scale(da, None)
        np.testing.assert_array_equal(out.values, da.values)


# ---------------------------------------------------------------------------
# Tests: stitch_events
# ---------------------------------------------------------------------------

class TestStitchEvents:
    def test_basic_stitch(self):
        ev1 = _make_event_da(hours=3, value=2.0)
        ev2 = _make_event_da(hours=4, value=5.0)

        seq = pd.DataFrame({
            "start_time": ["2020-01-01T00:00", "2020-01-01T06:00"],
            "end_time": ["2020-01-01T02:00", "2020-01-01T09:00"],
            "duration_hours": [3, 4],
            "gap_before_hours": [0, 3],
        })
        cube = stitch_events(seq, [ev1, ev2], "2020-01-01", "2020-01-01T11:00")

        assert cube.sizes["time"] == 12  # hours 0..11
        # Hours 0-2: event 1 (value 2)
        np.testing.assert_allclose(cube.isel(time=0).values, 2.0)
        # Hours 3-5: dry gap (value 0)
        np.testing.assert_allclose(cube.isel(time=4).values, 0.0)
        # Hours 6-9: event 2 (value 5)
        np.testing.assert_allclose(cube.isel(time=7).values, 5.0)

    def test_time_axis_continuous(self):
        ev = _make_event_da(hours=5, value=1.0)
        seq = pd.DataFrame({
            "start_time": ["2020-06-01T02:00"],
            "end_time": ["2020-06-01T06:00"],
            "duration_hours": [5],
            "gap_before_hours": [0],
        })
        cube = stitch_events(seq, [ev], "2020-06-01", "2020-06-01T10:00")
        times = cube["time"].values
        diffs = np.diff(times.astype("int64"))
        assert np.all(diffs == diffs[0])  # uniform spacing

    def test_dry_gap_is_zero(self):
        ev = _make_event_da(hours=2, value=10.0)
        seq = pd.DataFrame({
            "start_time": ["2020-01-01T05:00"],
            "end_time": ["2020-01-01T06:00"],
            "duration_hours": [2],
            "gap_before_hours": [5],
        })
        cube = stitch_events(seq, [ev], "2020-01-01", "2020-01-01T09:00")
        # Hours 0-4 should be dry
        assert float(cube.isel(time=slice(0, 5)).sum()) == 0.0


# ---------------------------------------------------------------------------
# Tests: postprocess
# ---------------------------------------------------------------------------

class TestPostprocess:
    def test_clip_negative(self):
        da = _make_event_da(hours=4, value=-1.0)
        out = postprocess_generated_cube(da)
        assert float(out.min()) >= 0

    def test_small_values_zeroed(self):
        da = _make_event_da(hours=4, value=1e-6)
        out = postprocess_generated_cube(da, PostprocessConfig(small_value_threshold=1e-4))
        np.testing.assert_allclose(out.values, 0.0)

    def test_clip_max(self):
        da = _make_event_da(hours=4, value=100.0)
        out = postprocess_generated_cube(da, PostprocessConfig(clip_max=50.0))
        assert float(out.max()) <= 50.0
