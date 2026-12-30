"""Data structures for retrieval configuration."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class RetrievalConfig:
    """Parameters for two-stage event retrieval."""

    # ── Stage 1: discrete filtering ──────────────────────────────────────
    match_event_type: bool = True
    """Require exact event_type match."""

    month_window: Optional[int] = 1
    """Allow candidates within ± this many months of the token's month.
    Uses circular distance (Dec↔Jan = 1). Set to *None* to disable."""

    duration_window: Optional[float] = None
    """Allow candidates within ± this many hours of the token's duration.
    Set to *None* to disable."""

    # ── Stage 2: continuous distance ─────────────────────────────────────
    features: list[str] = field(default_factory=lambda: [
        "duration_hours",
        "total_volume",
        "peak_intensity",
        "mean_intensity",
        "wet_area_mean",
    ])
    """Feature columns used in distance computation (z-score standardized)."""

    feature_weights: Optional[dict[str, float]] = None
    """Optional per-feature weights. If *None*, all features weighted equally."""

    # ── General ──────────────────────────────────────────────────────────
    event_type_column: str = "event_type"
    month_column: str = "month"
    duration_column: str = "duration_hours"
    event_id_column: str = "event_id"
