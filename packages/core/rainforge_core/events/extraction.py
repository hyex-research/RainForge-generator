"""Domain-level precipitation event extraction."""

from __future__ import annotations

import pandas as pd
import xarray as xr

from ..exceptions import ValidationError
from .features import tail_features_from_summaries
from .models import EventCatalog, EventExtractionConfig, EventRecord
from .summary import compute_timestep_summaries

REQUIRED_DIMS = {"time", "y", "x"}


def _validate_input(da: xr.DataArray) -> None:
    """Ensure DataArray has the expected (time, y, x) structure."""
    if set(da.dims) != REQUIRED_DIMS:
        raise ValidationError(
            f"Expected dims {REQUIRED_DIMS}, got {set(da.dims)}. "
            "Run io.normalize_dataset first."
        )


def _segment_wet_runs(
    wet_flags: list[bool],
    max_gap: int,
) -> list[tuple[int, int]]:
    """Identify contiguous wet runs, bridging short dry gaps.

    Returns a list of (start_idx, end_idx) inclusive pairs.
    """
    n = len(wet_flags)
    if n == 0:
        return []

    # First pass: find raw wet runs
    runs: list[tuple[int, int]] = []
    i = 0
    while i < n:
        if wet_flags[i]:
            start = i
            while i < n and wet_flags[i]:
                i += 1
            runs.append((start, i - 1))
        else:
            i += 1

    if not runs:
        return []

    # Second pass: merge runs separated by gaps <= max_gap
    merged: list[tuple[int, int]] = [runs[0]]
    for start, end in runs[1:]:
        prev_start, prev_end = merged[-1]
        gap = start - prev_end - 1
        if gap <= max_gap:
            merged[-1] = (prev_start, end)
        else:
            merged.append((start, end))

    return merged


def extract_events(
    da: xr.DataArray,
    config: EventExtractionConfig | None = None,
) -> EventCatalog:
    """Extract domain-level precipitation events from a 3D DataArray.

    Parameters
    ----------
    da : xr.DataArray
        Precipitation with dims (time, y, x), hourly resolution assumed.
    config : EventExtractionConfig, optional
        Extraction parameters. Defaults are used if *None*.

    Returns
    -------
    EventCatalog
        Catalog of identified events with computed features.

    Raises
    ------
    ValidationError
        If input dimensions are not (time, y, x).
    """
    if config is None:
        config = EventExtractionConfig()

    _validate_input(da)

    # Step 1: per-timestep summaries
    summaries = compute_timestep_summaries(da, config)
    wet_flags = [s.is_wet for s in summaries]

    # Step 2: segment into events (with gap bridging)
    runs = _segment_wet_runs(wet_flags, config.max_gap_hours)

    # Step 3: build event records with filtering
    events: list[EventRecord] = []
    eid = 0
    for start_idx, end_idx in runs:
        duration = end_idx - start_idx + 1

        if duration < config.min_duration_hours:
            continue

        subs = summaries[start_idx: end_idx + 1]
        total_vol = sum(s.total_volume for s in subs)

        if total_vol < config.min_total_volume:
            continue

        t0 = subs[0].time
        t1 = subs[-1].time
        t0_pd = pd.Timestamp(t0)
        wet_fracs = [s.wet_area_fraction for s in subs]
        tail = tail_features_from_summaries(subs)

        events.append(EventRecord(
            event_id=eid,
            start_time=t0,
            end_time=t1,
            duration_hours=duration,
            month=t0_pd.month,
            day_of_year=t0_pd.day_of_year,
            start_hour=t0_pd.hour,
            season=EventRecord.season_of(t0_pd.month),
            total_volume=round(total_vol, 4),
            peak_intensity=round(max(s.peak_intensity for s in subs), 4),
            mean_intensity=round(
                sum(s.domain_mean for s in subs) / len(subs), 4
            ),
            wet_area_mean=round(sum(wet_fracs) / len(wet_fracs), 4),
            wet_area_max=round(max(wet_fracs), 4),
            peak24_areal=tail["peak24_areal"],
            centroid_y=tail["centroid_y"],
            centroid_x=tail["centroid_x"],
        ))
        eid += 1

    return EventCatalog(events=events, config=config)
