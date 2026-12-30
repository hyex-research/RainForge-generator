# `rainforge_core.events` — Domain-Level Precipitation Event Extraction

## Overview

The `events` module identifies discrete precipitation events from a continuous
hourly time series. It operates at the **domain level**: each timestep is
classified as wet or dry based on the entire spatial domain, and contiguous wet
periods (with optional gap bridging) form events.

This module sits directly after `io` in the pipeline and produces the event
catalog that drives downstream analysis (weather-state classification, stochastic
generation, evaluation).

### What Is a Domain-Level Event?

A domain-level event is a contiguous period during which the study area
experiences precipitation. Specifically:

1. At each timestep, count how many grid cells exceed a **threshold** intensity.
2. If the wet-cell fraction exceeds `wet_fraction_threshold`, the timestep is
   marked **wet** (default: any single cell above threshold is enough).
3. Consecutive wet timesteps form a **raw wet run**.
4. Two raw runs separated by a dry gap of at most `max_gap_hours` are **bridged**
   into a single event.
5. Events shorter than `min_duration_hours` or with total volume below
   `min_total_volume` are **discarded**.

This approach is simple, interpretable, and sufficient for the MVP. It does not
attempt to track individual storm objects or connected components across space.

---

## API Reference

### `extract_events`

```python
extract_events(
    da: xr.DataArray,
    config: EventExtractionConfig | None = None,
) -> EventCatalog
```

The main entry point. Takes a normalized precipitation DataArray and returns a
catalog of identified events.

**Parameters**

| Parameter | Type | Description |
|---|---|---|
| `da` | `xr.DataArray` | Normalized precipitation with dims `(time, y, x)` |
| `config` | `EventExtractionConfig`, optional | Extraction parameters (see below) |

**Returns**: `EventCatalog` containing all events that pass filtering.

**Raises**: `ValidationError` — if `da.dims` is not `{time, y, x}`.

**Example**

```python
from rainforge_core.events import extract_events, EventExtractionConfig

catalog = extract_events(da, EventExtractionConfig(
    threshold=0.1,
    min_duration_hours=3,
    max_gap_hours=2,
    min_total_volume=10.0,
))
print(f"Found {len(catalog)} events")
```

---

### `build_event_store`

```python
build_event_store(
    da: xr.DataArray,
    catalog: EventCatalog,
    out_path: str,
) -> EventStore
```

Extracts the time-space slice for each event in the catalog and saves it as an
independent Zarr store under `out_path/`.

Each event is saved as `event_<id>.zarr` (zero-padded to 4 digits). The returned
`EventStore` contains a mapping from `event_id` to the Zarr path.

**Parameters**

| Parameter | Type | Description |
|---|---|---|
| `da` | `xr.DataArray` | Full normalized precipitation array |
| `catalog` | `EventCatalog` | Previously extracted catalog |
| `out_path` | `str` | Directory for event Zarr stores |

**Returns**: `EventStore` with paths to all saved slices.

---

### `label_event_series`

```python
label_event_series(
    da: xr.DataArray,
    catalog: EventCatalog,
) -> pd.DataFrame
```

Produces a per-timestep label table covering the full time range of `da`.

**Returns**: a `pd.DataFrame` with columns:

| Column | Type | Description |
|---|---|---|
| `time` | `datetime64[ns]` | Timestep |
| `event_id` | `int` | Event ID, or `-1` for dry timesteps |
| `label` | `str` | `"event_<id>"` or `"dry"` |

---

### `compute_timestep_summaries`

```python
compute_timestep_summaries(
    da: xr.DataArray,
    config: EventExtractionConfig,
) -> list[TimestepSummary]
```

Lower-level function that computes domain-wide statistics for every timestep.
Called internally by `extract_events`, but exposed for inspection and debugging.

**Returns**: one `TimestepSummary` per timestep (see data structures below).

---

## Data Structures

### `EventExtractionConfig`

```python
@dataclass
class EventExtractionConfig:
    threshold: float = 0.1
    wet_fraction_threshold: float = 0.0
    min_duration_hours: int = 1
    max_gap_hours: int = 2
    min_total_volume: float = 0.0
```

| Field | Default | Description |
|---|---|---|
| `threshold` | `0.1` | Precipitation intensity (same unit as input) above which a grid cell is considered wet |
| `wet_fraction_threshold` | `0.0` | Minimum fraction of wet cells for a timestep to be wet. `0.0` means any single wet cell qualifies. |
| `min_duration_hours` | `1` | Events shorter than this are discarded |
| `max_gap_hours` | `2` | Dry gaps up to this length are bridged into the surrounding event |
| `min_total_volume` | `0.0` | Events with total precipitation volume below this are discarded |

### `EventRecord`

Feature record for one identified event.

```python
@dataclass
class EventRecord:
    event_id: int
    start_time: np.datetime64
    end_time: np.datetime64
    duration_hours: int
    month: int              # 1–12
    day_of_year: int        # 1–366
    start_hour: int         # 0–23
    season: str             # "DJF", "MAM", "JJA", "SON"
    total_volume: float     # sum of domain totals across all timesteps
    peak_intensity: float   # max of per-timestep peak grid-cell value
    mean_intensity: float   # mean of per-timestep domain means
    wet_area_mean: float    # mean wet-cell fraction across timesteps
    wet_area_max: float     # max wet-cell fraction across timesteps
```

**Feature definitions**:

- **`total_volume`**: `sum(domain_total_per_timestep)` — the spatial sum at each
  timestep, summed over all timesteps in the event.
- **`peak_intensity`**: the single highest grid-cell value observed at any
  timestep during the event.
- **`mean_intensity`**: the average of per-timestep domain-mean precipitation
  (including dry cells within the domain).
- **`wet_area_mean / wet_area_max`**: fraction of grid cells exceeding the
  threshold, averaged / maximized over the event's timesteps.
- **`season`**: derived from `month` using standard meteorological seasons
  (DJF = Dec–Feb, MAM = Mar–May, JJA = Jun–Aug, SON = Sep–Nov).

### `EventCatalog`

```python
@dataclass
class EventCatalog:
    events: list[EventRecord]
    config: EventExtractionConfig
```

- `len(catalog)` returns the number of events.
- `catalog.to_dataframe()` converts to a `pd.DataFrame` for tabular analysis or
  export to CSV/Parquet.

### `EventStore`

```python
@dataclass
class EventStore:
    store_path: str                    # base directory
    catalog: EventCatalog
    event_paths: dict[int, str]        # event_id -> Zarr path
```

### `TimestepSummary`

```python
@dataclass
class TimestepSummary:
    time: np.datetime64
    is_wet: bool
    domain_mean: float
    total_volume: float
    wet_area_fraction: float
    peak_intensity: float
    centroid_y: float | None    # precipitation-weighted centroid
    centroid_x: float | None
```

---

## Extraction Algorithm

The algorithm proceeds in three stages:

### Stage 1 — Timestep Classification

For each hourly timestep `t`:

1. Compute `wet_mask = precip[t] > threshold` over the full spatial grid.
2. Compute `wet_fraction = count(wet_mask) / total_cells`.
3. Mark `t` as **wet** if `wet_fraction > wet_fraction_threshold`.
4. Record domain-wide statistics: mean, total, peak, wet fraction, centroid.

### Stage 2 — Segmentation with Gap Bridging

1. Scan the wet/dry flag sequence to identify contiguous **wet runs**.
2. Merge consecutive runs whose intervening dry gap is `<= max_gap_hours`.
3. Each merged run becomes a candidate event.

**Example** (`max_gap_hours=2`):

```
Hour:  0  1  2  3  4  5  6  7  8  9 10 11 12
Wet:   .  W  W  W  .  .  W  W  W  .  .  .  W
                     gap=2 (bridged)    gap=3 (split)
Result: [--- event 0 (hours 1–8) ---]      [event 1]
```

### Stage 3 — Filtering

Candidate events are discarded if:
- `duration_hours < min_duration_hours`, or
- `total_volume < min_total_volume`

Surviving events are assigned sequential IDs starting from 0.

---

## Typical Workflow

```python
from rainforge_core.io import load_dataset, normalize_dataset, NormalizeConfig
from rainforge_core.events import (
    extract_events, build_event_store, label_event_series,
    EventExtractionConfig,
)

# Load & normalize
da = load_dataset("data/precip_2020.nc", variable="precipitation")
da = normalize_dataset(da, NormalizeConfig(unit="mm/h"))

# Extract events
config = EventExtractionConfig(
    threshold=0.1,
    min_duration_hours=3,
    max_gap_hours=2,
    min_total_volume=10.0,
)
catalog = extract_events(da, config)

# Inspect
df = catalog.to_dataframe()
print(df[["event_id", "duration_hours", "season", "peak_intensity"]])

# Save event slices
store = build_event_store(da, catalog, "output/event_slices")

# Hourly labels
labels = label_event_series(da, catalog)
labels.to_csv("output/hourly_labels.csv", index=False)
```

---

## Input Contract

This module expects a **normalized** `xr.DataArray` as produced by `io.normalize_dataset`:

| Property | Requirement |
|---|---|
| Dimensions | Exactly `(time, y, x)` |
| Time | `datetime64[ns]`, monotonically increasing, hourly resolution assumed |
| Values | `float32` or `float64`, precipitation rate (e.g. mm/h) |
| Name | Any (not enforced), typically `"precip"` |

If the dimensions do not match, `extract_events` raises `ValidationError`.

## Output Contract (for Downstream Modules)

The `states` module and other downstream consumers can rely on:

| Output | Format | Key Properties |
|---|---|---|
| `EventCatalog` | In-memory or `.to_dataframe()` | One row per event, sequential IDs from 0 |
| Event catalog file | CSV or Parquet via `df.to_csv()` / `df.to_parquet()` | Columns listed in `EventRecord` |
| Hourly labels | `pd.DataFrame` | Every timestep covered; `event_id=-1` for dry |
| Event slices | Per-event Zarr stores | Same dims `(time, y, x)`, time range matches `start_time..end_time` |

---

## File Layout

```
events/
├── __init__.py      # Public API exports
├── models.py        # EventExtractionConfig, EventRecord, EventCatalog, EventStore, TimestepSummary
├── summary.py       # compute_timestep_summaries()
├── extraction.py    # extract_events(), segmentation logic
├── labeling.py      # label_event_series()
├── store.py         # build_event_store()
└── README.md        # This file
```
