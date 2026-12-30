"""Shared fixtures: a small synthetic project (record, catalog, event store)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from rainforge_core.events import EventExtractionConfig, build_event_store, extract_events
from rainforge_core.states import ClusterTypeConfig, assign_event_types_cluster


def make_record(n_hours: int = 3000, ny: int = 12, nx: int = 12, n_events: int = 40,
                seed: int = 3) -> xr.DataArray:
    """Hourly record of Gaussian-blob storms with dry gaps, on a 0.1-degree grid."""
    rng = np.random.default_rng(seed)
    data = np.zeros((n_hours, ny, nx), dtype="float32")
    yy, xx = np.indices((ny, nx))
    t = 24
    for _ in range(n_events):
        dur = int(rng.integers(6, 60))
        if t + dur + 14 >= n_hours:
            break
        cy, cx = rng.uniform(2, ny - 3), rng.uniform(2, nx - 3)
        amp = float(rng.lognormal(mean=0.5, sigma=0.8))
        sig = float(rng.uniform(1.5, 3.5))
        blob = np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * sig ** 2))
        for h in range(dur):
            shape = np.sin(np.pi * (h + 0.5) / dur)       # rise-peak-decay
            data[t + h] = amp * shape * blob
        t += dur + int(rng.integers(14, 60))
    times = np.datetime64("2010-01-01") + np.arange(n_hours).astype("timedelta64[h]")
    return xr.DataArray(data, dims=["time", "y", "x"],
                        coords={"time": times, "y": 20.0 + 0.1 * np.arange(ny),
                                "x": 40.0 + 0.1 * np.arange(nx)}, name="precip")


@pytest.fixture(scope="session")
def mini_project(tmp_path_factory):
    record = make_record()
    cfg = EventExtractionConfig(threshold=0.1, wet_fraction_threshold=0.0,
                                min_duration_hours=1, max_gap_hours=12)
    catalog = extract_events(record, cfg)
    store_dir = tmp_path_factory.mktemp("store")
    store = build_event_store(record, catalog, str(store_dir))
    df = catalog.to_dataframe()
    typed, _ = assign_event_types_cluster(df, ClusterTypeConfig(n_clusters=3))
    return {"record": record, "config": cfg, "catalog": typed,
            "event_paths": store.event_paths, "untyped": df}
