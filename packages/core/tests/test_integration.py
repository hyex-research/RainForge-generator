"""Integration test: io → events end-to-end pipeline."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from rainforge_core import ValidationError
from rainforge_core.events import (
    EventExtractionConfig,
    build_event_store,
    extract_events,
    label_event_series,
)
from rainforge_core.io import (
    NormalizeConfig,
    load_dataset,
    normalize_dataset,
    profile_dataset,
    save_profile_json,
)


def _make_synthetic_nc(path: Path) -> str:
    """Write a synthetic precipitation netCDF file with known event structure.

    Layout (100 hours):
      hours  0–9:   dry
      hours 10–24:  event A  (15 h, moderate rain)
      hours 25–30:  dry gap  (6 h, exceeds max_gap=2)
      hours 31–38:  event B  (8 h, heavy rain)
      hours 39–40:  dry gap  (2 h, within max_gap=2)
      hours 41–46:  event B continued after bridge  (6 h)
      hours 47–99:  dry
    """
    rng = np.random.default_rng(123)
    nt, ny, nx = 100, 4, 4
    times = np.arange(nt, dtype="timedelta64[1h]") + np.datetime64("2020-06-01")
    data = np.zeros((nt, ny, nx), dtype="float32")

    # Event A
    data[10:25] = rng.uniform(1.0, 5.0, size=(15, ny, nx)).astype("float32")
    # Event B (two bursts bridged by 2-h gap)
    data[31:39] = rng.uniform(2.0, 10.0, size=(8, ny, nx)).astype("float32")
    data[41:47] = rng.uniform(2.0, 8.0, size=(6, ny, nx)).astype("float32")

    ds = xr.Dataset({
        "rain": xr.DataArray(
            data,
            dims=["time", "y", "x"],
            coords={
                "time": times,
                "y": np.arange(ny, dtype=float),
                "x": np.arange(nx, dtype=float),
            },
        )
    })
    nc_path = str(path / "synthetic.nc")
    ds.to_netcdf(nc_path)
    return nc_path


class TestEndToEndPipeline:
    """Full pipeline: load → normalize → profile → extract → label → store."""

    def test_full_pipeline(self, tmp_path):
        # -- io: load & normalize --
        nc_path = _make_synthetic_nc(tmp_path)
        da_raw = load_dataset(nc_path, variable="rain")
        da = normalize_dataset(da_raw, NormalizeConfig(unit="mm/h"))

        assert da.name == "precip"
        assert set(da.dims) == {"time", "y", "x"}
        assert da.attrs["units"] == "mm/h"

        # -- io: profile --
        profile = profile_dataset(da)
        assert profile.shape == (100, 4, 4)
        assert profile.missing_ratio == 0.0

        profile_path = str(tmp_path / "profile.json")
        save_profile_json(profile, profile_path)
        assert Path(profile_path).exists()

        # -- events: extract --
        cfg = EventExtractionConfig(
            threshold=0.1,
            min_duration_hours=3,
            max_gap_hours=2,
            min_total_volume=1.0,
        )
        catalog = extract_events(da, cfg)

        # We expect exactly 2 events:
        #   Event 0: hours 10–24 (15 h)
        #   Event 1: hours 31–46 (16 h, bridged across 2-h gap at 39-40)
        assert len(catalog) == 2
        assert catalog.events[0].duration_hours == 15
        assert catalog.events[1].duration_hours == 16  # 8 + 2(gap) + 6

        # Check features are populated
        for ev in catalog.events:
            assert ev.peak_intensity > 0
            assert ev.total_volume > 0
            assert ev.season == "JJA"

        # -- events: catalog to DataFrame --
        df_cat = catalog.to_dataframe()
        assert len(df_cat) == 2
        assert set(df_cat.columns) >= {
            "event_id", "duration_hours", "season",
            "peak_intensity", "total_volume",
        }

        # -- events: labels --
        df_labels = label_event_series(da, catalog)
        assert len(df_labels) == 100
        # Dry hours should be majority
        n_dry = (df_labels["event_id"] == -1).sum()
        n_event = (df_labels["event_id"] >= 0).sum()
        assert n_dry > n_event
        assert n_event == 15 + 16  # total event hours

        # -- events: store --
        store = build_event_store(da, catalog, str(tmp_path / "events"))
        assert len(store.event_paths) == 2
        for eid, zpath in store.event_paths.items():
            assert Path(zpath).exists()
            reloaded = xr.open_zarr(zpath, consolidated=False)
            assert "precip" in reloaded.data_vars

    def test_wrong_dims_raises_validation_error(self):
        """events.extract_events rejects data with wrong dim names."""
        da = xr.DataArray(
            np.zeros((10, 3, 3)),
            dims=["time", "lat", "lon"],
        )
        with pytest.raises(ValidationError):
            extract_events(da)

    def test_shared_validation_error_is_same_class(self):
        """io and events raise the same ValidationError type."""
        from rainforge_core.io import ValidationError as IoVE
        from rainforge_core.events import ValidationError as EvVE
        assert IoVE is EvVE
