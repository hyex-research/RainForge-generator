"""Per-event *tail* features: the peak 24-hour areal accumulation and the storm centroid.

The peak 24-hour areal (domain-mean) accumulation is the one scalar magnitude
``M`` that the upper-tail machinery uses everywhere: the peaks-over-threshold
fit that extrapolates areal extremes beyond the record, the switch that decides
whether a generated token is "large", the rescaling target of a tail analog and
the quantity a design storm is rescaled to. Defining it once here, and computing
it from the same hourly domain means the event extractor already produces, is
what keeps those four uses consistent.

The centroid is the volume-weighted mean of the per-hour wet-cell centroids and
is stored for diagnostics (how spread out the source storms of an ensemble are).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from ..exceptions import ValidationError
from .models import EventExtractionConfig, TimestepSummary
from .summary import compute_timestep_summaries

PEAK_WINDOW_HOURS = 24
"""Accumulation window of the tail magnitude (hours). Fixed: the column name
``peak24_areal`` carries it, and every consumer assumes the same window."""

PEAK_AREAL_COLUMN = "peak24_areal"
CENTROID_COLUMNS = ("centroid_y", "centroid_x")
TAIL_FEATURE_COLUMNS = (PEAK_AREAL_COLUMN, *CENTROID_COLUMNS)


def rolling_sum(values: np.ndarray, window: int) -> np.ndarray:
    """Sum over every length-``window`` run of *values*; the total when shorter."""
    v = np.asarray(values, dtype=float)
    if window <= 0:
        raise ValidationError(f"window must be positive, got {window}")
    if v.size < window:
        return np.array([v.sum()])
    cs = np.concatenate([[0.0], np.cumsum(v)])
    return cs[window:] - cs[:-window]


def peak_areal_accumulation(domain_means, window_hours: int = PEAK_WINDOW_HOURS) -> float:
    """Largest ``window_hours`` accumulation of an hourly domain-mean series.

    Missing hours count as dry (NaN -> 0), matching how the extractor treats
    all-missing frames. A series shorter than the window returns its total, so
    a 6-hour storm's "peak 24-hour" accumulation is simply its depth.
    """
    v = np.nan_to_num(np.asarray(domain_means, dtype=float), nan=0.0)
    if v.size == 0:
        return 0.0
    return float(rolling_sum(v, window_hours).max())


def volume_weighted_centroid(summaries: list[TimestepSummary]) -> tuple[float | None, float | None]:
    """Volume-weighted mean of the per-hour wet-cell centroids, in grid coordinates."""
    num_y = num_x = den = 0.0
    for s in summaries:
        if s.centroid_y is None or s.centroid_x is None:
            continue
        w = float(s.total_volume)
        if not np.isfinite(w) or w <= 0:
            continue
        num_y += w * float(s.centroid_y)
        num_x += w * float(s.centroid_x)
        den += w
    if den <= 0:
        return None, None
    return num_y / den, num_x / den


def tail_features_from_summaries(summaries: list[TimestepSummary]) -> dict:
    """The tail feature triple of one event from its hourly summaries."""
    peak = peak_areal_accumulation([s.domain_mean for s in summaries], PEAK_WINDOW_HOURS)
    cy, cx = volume_weighted_centroid(summaries)
    return {PEAK_AREAL_COLUMN: round(peak, 4),
            "centroid_y": None if cy is None else round(cy, 4),
            "centroid_x": None if cx is None else round(cx, 4)}


def has_tail_features(catalog: pd.DataFrame) -> bool:
    return all(c in catalog.columns for c in TAIL_FEATURE_COLUMNS)


def add_tail_features(
    catalog: pd.DataFrame,
    event_paths: dict[int, str],
    config: EventExtractionConfig,
    overwrite: bool = False,
) -> pd.DataFrame:
    """Add the tail feature columns to a catalog built before they existed.

    Each event's stored space-time slice is summarized with exactly the
    extractor's per-hour summary (same wet threshold, same NaN handling), so the
    values equal what :func:`extract_events` now writes at extraction time. All
    other columns are returned untouched.
    """
    if has_tail_features(catalog) and not overwrite:
        return catalog
    out = catalog.copy()
    rows = []
    for eid in out["event_id"].astype(int):
        if eid not in event_paths:
            raise ValidationError(f"Event {eid} has no stored slice; cannot compute tail features")
        path = event_paths[eid]
        if not Path(path).exists():
            raise ValidationError(f"Event store path does not exist: {path}")
        ds = xr.open_zarr(path, consolidated=False)
        da = ds[list(ds.data_vars)[0]].load()
        rows.append(tail_features_from_summaries(compute_timestep_summaries(da, config)))
    feats = pd.DataFrame(rows, index=out.index)
    for c in TAIL_FEATURE_COLUMNS:
        out[c] = feats[c].astype(float)
    return out
