# `rainforge_core.io` — Precipitation Data I/O

## Overview

The `io` module is the entry point of the RainForge processing pipeline. It handles
reading raw precipitation files, validating and normalizing them into a standard
internal representation, computing summary profiles, and persisting results.

All downstream modules (events, states, generation) expect data that has passed
through this module's normalization step.

### Capabilities

| Capability | Function | Description |
|---|---|---|
| **Load** | `load_dataset` | Read a precipitation variable from netCDF or Zarr into an `xr.DataArray` |
| **Normalize** | `normalize_dataset` | Validate structure and rename dims/variable to standard names |
| **Profile** | `profile_dataset` | Compute a statistical summary of the dataset |
| **Save** | `save_project_dataset` | Write a normalized DataArray to a project Zarr store |

### Standard Internal Representation

After normalization, every dataset conforms to:

- **Dimensions**: `(time, y, x)` — temporal, then two spatial axes
- **Variable name**: `precip`
- **Dtype**: preserved from source (typically `float32`)
- **Attributes**: `units` (e.g. `"mm/h"`) stored in `da.attrs["units"]`
- **Time**: monotonically increasing, no duplicates, `datetime64[ns]`

---

## API Reference

### `load_dataset`

```python
load_dataset(
    path: str,
    variable: str,
    dims: dict[str, str] | DimMapping | None = None,
) -> xr.DataArray
```

Reads a single precipitation variable from a file on disk.

**Parameters**

| Parameter | Type | Description |
|---|---|---|
| `path` | `str` | Path to a `.nc`, `.nc4`, or `.zarr` file/directory |
| `variable` | `str` | Name of the precipitation variable in the source file |
| `dims` | `dict` or `DimMapping`, optional | Maps standard names (`time`, `y`, `x`) to the source dimension names. If the source already uses standard names, this can be omitted. |

**Returns**: `xr.DataArray` with dimensions renamed to standard names (if mapping provided).

**Raises**:
- `ValueError` — unsupported file format
- `KeyError` — variable not found in the dataset

**Example**

```python
from rainforge_core.io import load_dataset, DimMapping

# Source file has dims (t, lat, lon) and variable "rainfall"
da = load_dataset(
    "data/raw/precip.nc",
    variable="rainfall",
    dims=DimMapping(time="t", y="lat", x="lon"),
)
# da.dims == ('time', 'y', 'x')
```

---

### `normalize_dataset`

```python
normalize_dataset(
    da: xr.DataArray,
    config: NormalizeConfig | None = None,
) -> xr.DataArray
```

Validates the input array and transforms it into the standard internal format.

**Validation checks**:
1. Data must be exactly 3-dimensional
2. Required dimensions (`time`, `y`, `x` — or their source equivalents) must exist
3. Time dimension must be monotonically increasing
4. Time dimension must contain no duplicates

**Normalization steps**:
1. Rename dimensions from source names to `time`, `y`, `x`
2. Set variable name to `config.variable_name` (default `"precip"`)
3. Attach unit string to `attrs["units"]` if provided

**Parameters**

| Parameter | Type | Description |
|---|---|---|
| `da` | `xr.DataArray` | Raw precipitation data (3D) |
| `config` | `NormalizeConfig`, optional | Controls dim mapping, variable name, and unit. Defaults assume standard names. |

**Returns**: a new `xr.DataArray` (input is not modified).

**Raises**: `ValidationError` — if any validation check fails.

---

### `profile_dataset`

```python
profile_dataset(da: xr.DataArray) -> DatasetProfile
```

Computes a statistical summary of a **normalized** DataArray.

**Requires**: dimensions must be `(time, y, x)` — run `normalize_dataset` first.

**Returns**: a `DatasetProfile` dataclass with the fields listed below.

---

### `save_project_dataset`

```python
save_project_dataset(
    da: xr.DataArray,
    project_path: str,
) -> str
```

Writes a normalized DataArray to `<project_path>/normalized.zarr`.

**Returns**: absolute path to the created Zarr store.

---

### `save_profile_json`

```python
save_profile_json(profile: DatasetProfile, path: str) -> None
```

Serializes a `DatasetProfile` to a JSON file. Creates parent directories if needed.

---

## Data Structures

### `DimMapping`

```python
@dataclass
class DimMapping:
    time: str = "time"
    y: str = "y"
    x: str = "x"
```

Maps the standard dimension roles to the actual names in a source file. For example,
if the source file uses `t` / `lat` / `lon`, create
`DimMapping(time="t", y="lat", x="lon")`.

### `NormalizeConfig`

```python
@dataclass
class NormalizeConfig:
    dim_mapping: DimMapping    # default: identity mapping
    variable_name: str = "precip"
    unit: str | None = None    # e.g. "mm/h"
```

### `DatasetProfile`

```python
@dataclass
class DatasetProfile:
    shape: tuple[int, int, int]         # (T, Y, X)
    dtype: str                          # e.g. "float32"
    time_start: str                     # ISO datetime
    time_end: str                       # ISO datetime
    time_step: str                      # median step as string
    spatial_resolution: tuple[float, float]  # (dy, dx)
    missing_ratio: float                # fraction of NaN cells
    monthly_stats: list[MonthlyStats]   # sorted by month
    unit: str | None                    # from attrs
```

### `MonthlyStats`

```python
@dataclass
class MonthlyStats:
    month: int      # 1–12
    min: float
    max: float
    mean: float
```

### `ValidationError`

Shared across all `rainforge_core` modules. Raised when input data fails structural
or consistency checks. Importable from `rainforge_core`, `rainforge_core.io`, or
`rainforge_core.events`.

---

## Typical Workflow

```python
from rainforge_core.io import (
    load_dataset, normalize_dataset, profile_dataset,
    save_project_dataset, save_profile_json,
    DimMapping, NormalizeConfig,
)

# 1. Load
da = load_dataset("input.nc", variable="tp",
                   dims=DimMapping(time="time", y="latitude", x="longitude"))

# 2. Normalize
da = normalize_dataset(da, NormalizeConfig(unit="mm/h"))

# 3. Profile
profile = profile_dataset(da)
save_profile_json(profile, "output/profile.json")

# 4. Save
save_project_dataset(da, "output/")
```

---

## File Layout

```
io/
├── __init__.py      # Public API exports
├── models.py        # DimMapping, NormalizeConfig, DatasetProfile, MonthlyStats
├── loader.py        # load_dataset()
├── normalize.py     # normalize_dataset(), validation logic
├── profile.py       # profile_dataset(), save_profile_json()
├── writer.py        # save_project_dataset()
└── README.md        # This file
```
