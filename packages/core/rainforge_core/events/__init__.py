"""Events module — domain-level precipitation event extraction."""

from ..exceptions import ValidationError
from .extraction import extract_events
from .features import (
    PEAK_AREAL_COLUMN, TAIL_FEATURE_COLUMNS, add_tail_features, has_tail_features,
    peak_areal_accumulation, rolling_sum,
)
from .labeling import label_event_series
from .models import EventCatalog, EventExtractionConfig, EventRecord, EventStore
from .store import build_event_store
from .summary import compute_timestep_summaries

__all__ = [
    "extract_events",
    "add_tail_features",
    "has_tail_features",
    "peak_areal_accumulation",
    "rolling_sum",
    "PEAK_AREAL_COLUMN",
    "TAIL_FEATURE_COLUMNS",
    "build_event_store",
    "label_event_series",
    "compute_timestep_summaries",
    "EventCatalog",
    "EventExtractionConfig",
    "EventRecord",
    "EventStore",
    "ValidationError",
]
