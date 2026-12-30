"""Save event time-space slices to Zarr."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import xarray as xr

from .models import EventCatalog, EventStore


def build_event_store(
    da: xr.DataArray,
    catalog: EventCatalog,
    out_path: str,
) -> EventStore:
    """Extract and save each event's time-space slice to a Zarr store.

    Each event is saved as ``<out_path>/event_<id>.zarr``.

    Parameters
    ----------
    da : xr.DataArray
        Full precipitation array (time, y, x).
    catalog : EventCatalog
        Previously extracted event catalog.
    out_path : str
        Directory for event Zarr stores.

    Returns
    -------
    EventStore
        Reference to the saved slices and their paths.
    """
    base = Path(out_path)
    base.mkdir(parents=True, exist_ok=True)

    times = da["time"].values
    event_paths: dict[int, str] = {}

    for ev in catalog.events:
        t_start = np.datetime64(ev.start_time, "ns")
        t_end = np.datetime64(ev.end_time, "ns")
        mask = (times >= t_start) & (times <= t_end)
        sliced = da.isel(time=mask)

        zpath = base / f"event_{ev.event_id:04d}.zarr"
        ds = sliced.to_dataset(name=sliced.name or "precip")
        ds.to_zarr(str(zpath), mode="w", consolidated=False)
        event_paths[ev.event_id] = str(zpath)

    return EventStore(
        store_path=str(base),
        catalog=catalog,
        event_paths=event_paths,
    )
