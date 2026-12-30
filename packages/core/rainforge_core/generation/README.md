# `rainforge_core.generation` — Precipitation Field Generation

## Overview

The `generation` module is the final synthesis step of the RainForge pipeline.
It takes a sampled event sequence (from `models`) with matched historical events
(from `retrieval`) and produces a continuous 3-D precipitation cube
`(time, y, x)`.

The process has three stages:

1. **Instantiate** — load each matched historical event slice from Zarr,
   optionally resample to a target duration and scale to a target intensity.
2. **Stitch** — place instantiated events onto a target hourly time axis,
   filling dry gaps with zeros.
3. **Postprocess** — clip negatives, zero out near-zero noise, optionally
   cap upper intensity.

---

## API Reference

### `instantiate_event`

```python
instantiate_event(
    event_id: int,
    event_paths: dict[int, str],
    target_duration: int | None = None,
    target_mean_intensity: float | None = None,
) -> xr.DataArray
```

Loads a historical event slice and transforms it to match a target spec.

**Temporal resampling**: nearest-neighbour along the time axis. Each target
timestep picks the source frame at the proportionally equivalent position.

**Intensity scaling**: `data *= target_mean / source_mean`, clipped ≥ 0.
Preserves the relative spatial pattern.

**Raises**: `ValidationError` — if the event ID is not in the store.

---

### `stitch_events`

```python
stitch_events(
    sequence: pd.DataFrame,
    instantiated: list[xr.DataArray],
    start_time: str | np.datetime64,
    end_time: str | np.datetime64,
) -> xr.DataArray
```

Concatenates instantiated events onto a target hourly time axis. The output
is initialized to all zeros; each event is written at its `start_time` offset.
Hours not covered by any event remain zero (dry gaps).

**Returns**: `xr.DataArray` with dims `(time, y, x)`, dtype `float32`.

---

### `postprocess_generated_cube`

```python
postprocess_generated_cube(
    cube: xr.DataArray,
    config: PostprocessConfig | None = None,
) -> xr.DataArray
```

Applies final corrections: lower clip, upper clip, and small-value zeroing.

---

## Data Structures

### `PostprocessConfig`

```python
@dataclass
class PostprocessConfig:
    clip_min: float = 0.0
    clip_max: float | None = None
    small_value_threshold: float = 1e-4
```

---

## Input Contract

| Input | Source | Requirements |
|---|---|---|
| `event_paths` | `EventStore.event_paths` | `dict[int, str]` mapping event IDs to Zarr paths |
| `sequence` | `models.sample_event_sequence` | DataFrame with `start_time`, `end_time`, `duration_hours` |
| `instantiated` | list from `instantiate_event` calls | 1:1 with sequence rows, each `(time, y, x)` |

## Output Contract

| Output | Format |
|---|---|
| Generated cube | `xr.DataArray`, dims `(time, y, x)`, hourly, non-negative, float32 |

---

## File Layout

```
generation/
├── __init__.py       # Public API exports
├── models.py         # PostprocessConfig
├── instantiate.py    # instantiate_event(), temporal/intensity transforms
├── stitch.py         # stitch_events()
├── postprocess.py    # postprocess_generated_cube()
└── README.md         # This file
```
