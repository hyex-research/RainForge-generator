"""Data structures for event type assignment configuration."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class BinSpec:
    """Define bin edges for a single feature.

    Values are assigned to bins 1..len(edges). A value <= edges[0] gets bin 1,
    a value > edges[-1] gets bin len(edges)+1.

    Example: ``BinSpec(edges=[3, 12])`` creates three bins:
      bin 1: value <= 3
      bin 2: 3 < value <= 12
      bin 3: value > 12
    """

    edges: list[float]


@dataclass
class RuleTypeConfig:
    """Configuration for rule-based event type assignment."""

    season_column: str = "season"
    """Column to use for the seasonal component of the label."""

    intensity_bins: BinSpec = field(
        default_factory=lambda: BinSpec(edges=[1.0, 5.0])
    )
    """Bins applied to ``mean_intensity``."""

    duration_bins: BinSpec = field(
        default_factory=lambda: BinSpec(edges=[6, 24])
    )
    """Bins applied to ``duration_hours``."""

    area_bins: BinSpec | None = None
    """Optional bins applied to ``wet_area_mean``. Set to *None* to omit."""

    intensity_column: str = "mean_intensity"
    duration_column: str = "duration_hours"
    area_column: str = "wet_area_mean"


@dataclass
class ClusterTypeConfig:
    """Configuration for KMeans-based event type assignment."""

    n_clusters: int = 6
    """Number of clusters."""

    features: list[str] = field(default_factory=lambda: [
        "duration_hours",
        "mean_intensity",
        "peak_intensity",
        "total_volume",
        "wet_area_mean",
    ])
    """Columns used as clustering features (will be z-score standardized)."""

    random_state: int = 42
    """Seed for reproducibility."""
