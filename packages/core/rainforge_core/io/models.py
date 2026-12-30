"""Data structures for I/O configuration and results."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class DimMapping:
    """Maps source dimension names to standard names (time, x, y)."""

    time: str = "time"
    x: str = "x"
    y: str = "y"


@dataclass
class NormalizeConfig:
    """Configuration for dataset normalization."""

    dim_mapping: DimMapping = field(default_factory=DimMapping)
    variable_name: str = "precip"
    unit: Optional[str] = None


@dataclass
class MonthlyStats:
    """Per-month statistics."""

    month: int
    min: float
    max: float
    mean: float


@dataclass
class DatasetProfile:
    """Summary profile of a precipitation dataset."""

    shape: tuple[int, int, int]
    dtype: str
    time_start: str
    time_end: str
    time_step: str
    spatial_resolution: tuple[float, float]
    missing_ratio: float
    monthly_stats: list[MonthlyStats]
    unit: Optional[str] = None
