"""Data structures for event extraction configuration and results."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd


@dataclass
class EventExtractionConfig:
    """Parameters controlling domain-level event segmentation."""

    threshold: float = 0.1
    """Precipitation rate (same unit as input) above which a grid cell is wet."""

    wet_fraction_threshold: float = 0.0
    """Minimum fraction of wet cells for a timestep to count as wet.
    0.0 means any single wet cell is enough."""

    min_duration_hours: int = 1
    """Events shorter than this are discarded."""

    max_gap_hours: int = 2
    """Dry gaps up to this length are bridged (merged into the event)."""

    min_total_volume: float = 0.0
    """Events with total volume below this are discarded."""


@dataclass
class TimestepSummary:
    """Domain-wide summary for a single timestep."""

    time: np.datetime64
    is_wet: bool
    domain_mean: float
    total_volume: float
    wet_area_fraction: float
    peak_intensity: float
    centroid_y: Optional[float] = None
    centroid_x: Optional[float] = None


@dataclass
class EventRecord:
    """Feature record for one identified precipitation event."""

    event_id: int
    start_time: np.datetime64
    end_time: np.datetime64
    duration_hours: int
    month: int
    day_of_year: int
    start_hour: int
    season: str
    total_volume: float
    peak_intensity: float
    mean_intensity: float
    wet_area_mean: float
    wet_area_max: float
    peak24_areal: float = float("nan")
    """Peak 24-hour areal (domain-mean) accumulation, the tail magnitude M."""
    centroid_y: Optional[float] = None
    centroid_x: Optional[float] = None
    """Volume-weighted storm centroid in grid coordinates (diagnostics)."""

    @staticmethod
    def season_of(month: int) -> str:
        if month in (12, 1, 2):
            return "DJF"
        if month in (3, 4, 5):
            return "MAM"
        if month in (6, 7, 8):
            return "JJA"
        return "SON"


@dataclass
class EventCatalog:
    """Collection of extracted events with their features."""

    events: list[EventRecord]
    config: EventExtractionConfig

    def to_dataframe(self) -> pd.DataFrame:
        if not self.events:
            return pd.DataFrame()
        rows = []
        for e in self.events:
            rows.append({
                "event_id": e.event_id,
                "start_time": e.start_time,
                "end_time": e.end_time,
                "duration_hours": e.duration_hours,
                "month": e.month,
                "day_of_year": e.day_of_year,
                "start_hour": e.start_hour,
                "season": e.season,
                "total_volume": e.total_volume,
                "peak_intensity": e.peak_intensity,
                "mean_intensity": e.mean_intensity,
                "wet_area_mean": e.wet_area_mean,
                "wet_area_max": e.wet_area_max,
                "peak24_areal": e.peak24_areal,
                "centroid_y": e.centroid_y,
                "centroid_x": e.centroid_x,
            })
        return pd.DataFrame(rows)

    def __len__(self) -> int:
        return len(self.events)


@dataclass
class EventStore:
    """Reference to saved event slices on disk."""

    store_path: str
    catalog: EventCatalog
    event_paths: dict[int, str] = field(default_factory=dict)
