"""Build the retrieval token of a generated event.

The token is the attribute vector retrieval compares against the catalog. It
takes every feature the macro layer co-sampled for the event (a real tuple of
one observed storm) and falls back to the per-type median only for features the
sequence does not carry. The magnitude ``peak24_areal`` and the id of the
source event travel with the token when present, so the tail rule can decide
whether the token is large and exclude its own source from the analog pool.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..events.features import PEAK_AREAL_COLUMN

DEFAULT_TOKEN_FEATURES = ("total_volume", "peak_intensity", "mean_intensity", "wet_area_mean")
SOURCE_ID_COLUMN = "source_event_id"
"""Sequence column carrying the catalog event the co-sampled attributes came from."""


def build_token(
    row: pd.Series,
    catalog: pd.DataFrame,
    features: tuple[str, ...] | list[str] = DEFAULT_TOKEN_FEATURES,
) -> pd.Series:
    """Retrieval token for one sequence row, filling missing features from per-type medians."""
    et = row.get("event_type")
    subset = (catalog[catalog["event_type"] == et]
              if "event_type" in catalog.columns and et in set(catalog["event_type"]) else catalog)
    tok = pd.Series(dtype=float)
    tok["event_type"] = et
    tok["duration_hours"] = float(row.get("duration_hours", 0.0))
    if "month" in row.index and pd.notna(row["month"]):
        tok["month"] = float(row["month"])
    elif "start_time" in row.index:
        tok["month"] = float(pd.Timestamp(row["start_time"]).month)
    for feat in features:
        if feat == "duration_hours":
            continue
        if feat in row.index and pd.notna(row[feat]):
            tok[feat] = float(row[feat])
        elif feat in subset.columns:
            tok[feat] = float(subset[feat].median())
        else:
            tok[feat] = 0.0
    # Tail machinery: magnitude and source id, only when the sequence carries them.
    if PEAK_AREAL_COLUMN in row.index and pd.notna(row[PEAK_AREAL_COLUMN]):
        tok[PEAK_AREAL_COLUMN] = float(row[PEAK_AREAL_COLUMN])
    if SOURCE_ID_COLUMN in row.index and pd.notna(row[SOURCE_ID_COLUMN]):
        tok[SOURCE_ID_COLUMN] = int(round(float(row[SOURCE_ID_COLUMN])))
    for extra in ("wet_area_max",):
        if extra in row.index and pd.notna(row[extra]) and extra not in tok.index:
            tok[extra] = float(row[extra])
    # Onset hour (diurnal phase) for the tail rule's soft hour term.
    if "start_hour" in row.index and pd.notna(row["start_hour"]):
        tok["start_hour"] = float(row["start_hour"])
    elif "start_time" in row.index and pd.notna(row["start_time"]):
        tok["start_hour"] = float(pd.Timestamp(row["start_time"]).hour)
    return tok


def token_source_id(token: pd.Series) -> int | None:
    v = token.get(SOURCE_ID_COLUMN) if SOURCE_ID_COLUMN in token.index else None
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return None
    return int(v)
