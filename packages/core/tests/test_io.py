"""Tests for rainforge_core.io module."""

import tempfile
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from rainforge_core.io import (
    DatasetProfile,
    DimMapping,
    NormalizeConfig,
    ValidationError,
    load_dataset,
    normalize_dataset,
    profile_dataset,
    save_project_dataset,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_synthetic(
    nt: int = 24,
    ny: int = 5,
    nx: int = 5,
    time_name: str = "time",
    y_name: str = "y",
    x_name: str = "x",
    var_name: str = "precip",
    start: str = "2020-01-01",
    freq: str = "h",
) -> xr.Dataset:
    """Create a small synthetic precipitation dataset."""
    rng = np.random.default_rng(42)
    times = np.arange(nt, dtype="timedelta64[1h]") + np.datetime64(start)
    data = rng.exponential(2.0, size=(nt, ny, nx)).astype("float32")
    da = xr.DataArray(
        data,
        dims=[time_name, y_name, x_name],
        coords={
            time_name: times,
            y_name: np.arange(ny, dtype=float),
            x_name: np.arange(nx, dtype=float),
        },
        name=var_name,
    )
    return da.to_dataset()


def _save_nc(ds: xr.Dataset, tmp_path: Path) -> str:
    path = str(tmp_path / "test.nc")
    ds.to_netcdf(path)
    return path


# ---------------------------------------------------------------------------
# Tests: load_dataset
# ---------------------------------------------------------------------------

class TestLoadDataset:
    def test_load_netcdf(self, tmp_path):
        ds = _make_synthetic()
        path = _save_nc(ds, tmp_path)
        da = load_dataset(path, variable="precip")
        assert da.shape == (24, 5, 5)
        assert set(da.dims) == {"time", "y", "x"}

    def test_load_zarr(self, tmp_path):
        ds = _make_synthetic()
        zpath = str(tmp_path / "test.zarr")
        ds.to_zarr(zpath, consolidated=False)
        da = load_dataset(zpath, variable="precip")
        assert da.shape == (24, 5, 5)

    def test_load_with_dim_mapping(self, tmp_path):
        ds = _make_synthetic(time_name="t", y_name="lat", x_name="lon")
        path = _save_nc(ds, tmp_path)
        da = load_dataset(
            path,
            variable="precip",
            dims={"time": "t", "y": "lat", "x": "lon"},
        )
        assert set(da.dims) == {"time", "y", "x"}

    def test_load_with_dim_mapping_object(self, tmp_path):
        ds = _make_synthetic(time_name="t", y_name="lat", x_name="lon")
        path = _save_nc(ds, tmp_path)
        da = load_dataset(
            path,
            variable="precip",
            dims=DimMapping(time="t", y="lat", x="lon"),
        )
        assert set(da.dims) == {"time", "y", "x"}

    def test_missing_variable_raises(self, tmp_path):
        ds = _make_synthetic()
        path = _save_nc(ds, tmp_path)
        with pytest.raises(ValidationError, match="no_such_var"):
            load_dataset(path, variable="no_such_var")

    def test_unsupported_format_raises(self, tmp_path):
        path = str(tmp_path / "test.csv")
        Path(path).write_text("a,b\n")
        with pytest.raises(ValidationError, match="Unsupported"):
            load_dataset(path, variable="precip")


# ---------------------------------------------------------------------------
# Tests: normalize_dataset
# ---------------------------------------------------------------------------

class TestNormalizeDataset:
    def test_basic_normalize(self, tmp_path):
        ds = _make_synthetic(time_name="t", y_name="lat", x_name="lon")
        da = ds["precip"]
        config = NormalizeConfig(
            dim_mapping=DimMapping(time="t", y="lat", x="lon"),
            unit="mm/h",
        )
        out = normalize_dataset(da, config)
        assert set(out.dims) == {"time", "y", "x"}
        assert out.name == "precip"
        assert out.attrs["units"] == "mm/h"

    def test_duplicate_time_raises(self, tmp_path):
        ds = _make_synthetic(nt=10)
        da = ds["precip"]
        # Introduce duplicate
        times = da["time"].values.copy()
        times[5] = times[4]
        da = da.assign_coords(time=times)
        with pytest.raises(ValidationError, match="duplicate"):
            normalize_dataset(da)

    def test_non_3d_raises(self):
        da = xr.DataArray(
            np.zeros((10, 5)),
            dims=["time", "y"],
            coords={"time": np.arange(10), "y": np.arange(5)},
        )
        with pytest.raises(ValidationError, match="3D"):
            normalize_dataset(da)

    def test_default_config_passthrough(self):
        """Data already using standard names should pass without config."""
        ds = _make_synthetic()
        da = ds["precip"]
        out = normalize_dataset(da)
        assert set(out.dims) == {"time", "y", "x"}


# ---------------------------------------------------------------------------
# Tests: profile_dataset
# ---------------------------------------------------------------------------

class TestProfileDataset:
    def test_profile_fields(self):
        ds = _make_synthetic(nt=48)  # 48 hours -> spans 2 days
        da = ds["precip"]
        da.attrs["units"] = "mm/h"
        profile = profile_dataset(da)

        assert isinstance(profile, DatasetProfile)
        assert profile.shape == (48, 5, 5)
        assert profile.dtype == "float32"
        assert profile.time_start is not None
        assert profile.time_end is not None
        assert profile.missing_ratio == 0.0
        assert len(profile.monthly_stats) >= 1
        assert profile.unit == "mm/h"

    def test_profile_with_nans(self):
        ds = _make_synthetic(nt=24)
        da = ds["precip"].copy()
        vals = da.values.copy()
        vals[0, 0, 0] = np.nan
        da = da.copy(data=vals)
        profile = profile_dataset(da)
        assert profile.missing_ratio > 0


# ---------------------------------------------------------------------------
# Tests: save_project_dataset
# ---------------------------------------------------------------------------

class TestSaveProjectDataset:
    def test_save_and_reload(self, tmp_path):
        ds = _make_synthetic()
        da = ds["precip"]
        out_path = save_project_dataset(da, str(tmp_path / "project"))
        assert Path(out_path).exists()

        reloaded = xr.open_zarr(out_path, consolidated=False)
        assert "precip" in reloaded.data_vars
        np.testing.assert_array_equal(
            reloaded["precip"].values, da.values
        )
