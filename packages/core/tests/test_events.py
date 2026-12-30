"""Tests for rainforge_core.events module."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from rainforge_core.events import (
    EventCatalog,
    EventExtractionConfig,
    extract_events,
    label_event_series,
)
from rainforge_core.events.extraction import _segment_wet_runs


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_precip(
    hours: int = 48,
    ny: int = 3,
    nx: int = 3,
    fill: float = 0.0,
    start: str = "2020-06-01",
) -> xr.DataArray:
    """Create a zero-filled precipitation DataArray."""
    times = np.arange(hours, dtype="timedelta64[1h]") + np.datetime64(start)
    data = np.full((hours, ny, nx), fill, dtype="float32")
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


def _inject_rain(da: xr.DataArray, start_h: int, end_h: int, value: float):
    """Set all spatial cells to *value* for hours [start_h, end_h)."""
    da.values[start_h:end_h, :, :] = value


# ---------------------------------------------------------------------------
# Tests: _segment_wet_runs
# ---------------------------------------------------------------------------

class TestSegmentWetRuns:
    def test_single_run(self):
        flags = [False, True, True, True, False]
        assert _segment_wet_runs(flags, max_gap=0) == [(1, 3)]

    def test_two_runs_gap_exceeds(self):
        flags = [True, True, False, False, False, True, True]
        # gap = 3, max_gap = 2 -> not bridged
        assert _segment_wet_runs(flags, max_gap=2) == [(0, 1), (5, 6)]

    def test_gap_bridged(self):
        flags = [True, True, False, False, True, True]
        # gap = 2, max_gap = 2 -> bridged
        assert _segment_wet_runs(flags, max_gap=2) == [(0, 5)]

    def test_empty(self):
        assert _segment_wet_runs([], max_gap=2) == []

    def test_all_dry(self):
        assert _segment_wet_runs([False] * 10, max_gap=2) == []


# ---------------------------------------------------------------------------
# Tests: extract_events
# ---------------------------------------------------------------------------

class TestExtractEvents:
    def test_single_event(self):
        da = _make_precip(hours=24)
        _inject_rain(da, 4, 10, value=5.0)  # 6-hour event
        config = EventExtractionConfig(threshold=0.1, min_duration_hours=1)
        catalog = extract_events(da, config)
        assert len(catalog) == 1
        ev = catalog.events[0]
        assert ev.duration_hours == 6
        assert ev.peak_intensity == 5.0

    def test_two_events_separated(self):
        da = _make_precip(hours=48)
        _inject_rain(da, 2, 6, value=3.0)    # event A: hours 2-5
        _inject_rain(da, 20, 25, value=4.0)   # event B: hours 20-24
        config = EventExtractionConfig(
            threshold=0.1, max_gap_hours=2, min_duration_hours=1,
        )
        catalog = extract_events(da, config)
        assert len(catalog) == 2
        assert catalog.events[0].duration_hours == 4
        assert catalog.events[1].duration_hours == 5

    def test_gap_bridging(self):
        da = _make_precip(hours=24)
        _inject_rain(da, 2, 5, value=2.0)   # wet hours 2-4
        # gap at hours 5-6 (2 hours dry)
        _inject_rain(da, 7, 10, value=2.0)  # wet hours 7-9
        config = EventExtractionConfig(
            threshold=0.1, max_gap_hours=2, min_duration_hours=1,
        )
        catalog = extract_events(da, config)
        assert len(catalog) == 1
        assert catalog.events[0].duration_hours == 8  # hours 2-9 inclusive

    def test_short_event_filtered(self):
        da = _make_precip(hours=24)
        _inject_rain(da, 5, 6, value=1.0)  # 1-hour event
        config = EventExtractionConfig(
            threshold=0.1, min_duration_hours=3,
        )
        catalog = extract_events(da, config)
        assert len(catalog) == 0

    def test_small_volume_filtered(self):
        da = _make_precip(hours=24)
        _inject_rain(da, 2, 5, value=0.2)  # low intensity, 3 hours
        config = EventExtractionConfig(
            threshold=0.1,
            min_duration_hours=1,
            min_total_volume=1000.0,  # unreachable
        )
        catalog = extract_events(da, config)
        assert len(catalog) == 0

    def test_event_features(self):
        da = _make_precip(hours=24, start="2020-07-15")
        _inject_rain(da, 3, 8, value=6.0)  # 5 hours
        config = EventExtractionConfig(threshold=0.1)
        catalog = extract_events(da, config)
        ev = catalog.events[0]
        assert ev.month == 7
        assert ev.season == "JJA"
        assert ev.start_hour == 3
        assert ev.mean_intensity > 0
        assert ev.wet_area_mean > 0
        assert ev.wet_area_max > 0

    def test_catalog_to_dataframe(self):
        da = _make_precip(hours=24)
        _inject_rain(da, 2, 8, value=3.0)
        catalog = extract_events(da, EventExtractionConfig(threshold=0.1))
        df = catalog.to_dataframe()
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 1
        assert "event_id" in df.columns
        assert "season" in df.columns


# ---------------------------------------------------------------------------
# Tests: label_event_series
# ---------------------------------------------------------------------------

class TestLabelEventSeries:
    def test_labels_correct(self):
        da = _make_precip(hours=24)
        _inject_rain(da, 4, 8, value=5.0)
        catalog = extract_events(da, EventExtractionConfig(threshold=0.1))
        df = label_event_series(da, catalog)

        assert len(df) == 24
        assert set(df.columns) == {"time", "event_id", "label"}

        # Hours 4-7 should be event_0
        event_rows = df[df["event_id"] == 0]
        assert len(event_rows) == 4

        # All other hours should be dry
        dry_rows = df[df["label"] == "dry"]
        assert len(dry_rows) == 20

    def test_no_events_all_dry(self):
        da = _make_precip(hours=12)
        catalog = extract_events(da, EventExtractionConfig(threshold=0.1))
        df = label_event_series(da, catalog)
        assert (df["label"] == "dry").all()
