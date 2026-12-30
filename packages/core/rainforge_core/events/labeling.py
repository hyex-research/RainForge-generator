"""Generate per-timestep event labels."""

from __future__ import annotations

import numpy as np
import pandas as pd
import xarray as xr

from .models import EventCatalog


def label_event_series(
    da: xr.DataArray,
    catalog: EventCatalog,
) -> pd.DataFrame:
    """Assign each timestep to an event_id or mark as dry.

    Returns
    -------
    pd.DataFrame
        Columns: ``time``, ``event_id`` (int or -1 for dry), ``label``
        (``"event_<id>"`` or ``"dry"``).
    """
    times = da["time"].values
    labels = np.full(len(times), -1, dtype=int)

    for ev in catalog.events:
        t_start = np.datetime64(ev.start_time, "ns")
        t_end = np.datetime64(ev.end_time, "ns")
        mask = (times >= t_start) & (times <= t_end)
        labels[mask] = ev.event_id

    df = pd.DataFrame({
        "time": times,
        "event_id": labels,
        "label": [
            f"event_{eid}" if eid >= 0 else "dry"
            for eid in labels
        ],
    })
    return df
