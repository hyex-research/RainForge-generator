# `rainforge_core.states` — Event Type Assignment

## Overview

The `states` module assigns a discrete `event_type` label to every event in the
catalog produced by `events`. These labels drive downstream sequence modelling:
the semi-Markov model in `models` operates over event types, not raw features.

Two complementary strategies are provided:

| Strategy | Function | Label Style | Use When |
|---|---|---|---|
| **Rule-based** | `assign_event_types_rule_based` | `JJA_int2_dur3_area1` | You need fully interpretable, domain-informed types |
| **KMeans** | `assign_event_types_cluster` | `0`, `1`, … `k-1` | You want data-driven grouping without manual thresholds |

Both return a copy of the input DataFrame with an `event_type` column appended.

---

## API Reference

### `assign_event_types_rule_based`

```python
assign_event_types_rule_based(
    catalog: pd.DataFrame,
    config: RuleTypeConfig | None = None,
) -> pd.DataFrame
```

Assigns interpretable labels by independently binning each feature and
concatenating the bin labels.

**Label format**: `<season>_int<bin>_dur<bin>[_area<bin>]`

Each component is a 1-indexed bin number. For example, with
`intensity_bins=BinSpec(edges=[1.0, 5.0])`:

| Intensity value | Bin |
|---|---|
| ≤ 1.0 | `int1` |
| (1.0, 5.0] | `int2` |
| > 5.0 | `int3` |

**Parameters**

| Parameter | Type | Description |
|---|---|---|
| `catalog` | `pd.DataFrame` | Event catalog with `season`, `mean_intensity`, `duration_hours` columns (and `wet_area_mean` if area bins are used) |
| `config` | `RuleTypeConfig`, optional | Bin edges and column names |

**Returns**: copy of `catalog` with `event_type` column.

**Raises**: `ValidationError` — if required columns are missing.

**Example**

```python
from rainforge_core.states import assign_event_types_rule_based, RuleTypeConfig
from rainforge_core.states.models import BinSpec

cfg = RuleTypeConfig(
    intensity_bins=BinSpec(edges=[1.0, 3.0]),
    duration_bins=BinSpec(edges=[6, 24]),
    area_bins=BinSpec(edges=[0.3, 0.7]),
)
df = assign_event_types_rule_based(catalog_df, cfg)
# df["event_type"] → "JJA_int2_dur3_area1", "DJF_int1_dur1", ...
```

---

### `assign_event_types_cluster`

```python
assign_event_types_cluster(
    catalog: pd.DataFrame,
    config: ClusterTypeConfig | None = None,
) -> tuple[pd.DataFrame, dict]
```

Z-score standardizes the selected features, runs KMeans, and returns integer
cluster labels plus a summary with cluster centers in original scale.

**Parameters**

| Parameter | Type | Description |
|---|---|---|
| `catalog` | `pd.DataFrame` | Event catalog |
| `config` | `ClusterTypeConfig`, optional | Feature columns, number of clusters, random seed |

**Returns**:
- `df` — copy of `catalog` with `event_type` column (int, 0-indexed)
- `summary` — dict with `n_clusters`, `features`, and per-cluster `count` / `center`

**Raises**: `ValidationError` — if required feature columns are missing.

**Example**

```python
from rainforge_core.states import assign_event_types_cluster, ClusterTypeConfig

df, summary = assign_event_types_cluster(catalog_df, ClusterTypeConfig(n_clusters=8))
print(summary["clusters"][0])
# {"cluster_id": 0, "count": 25, "center": {"duration_hours": 8.3, ...}}
```

---

### `save_event_type_definition`

```python
save_event_type_definition(definition: dict, out_path: str) -> None
```

Writes any dict (rule config, cluster summary, etc.) to a JSON file. Creates
parent directories if needed.

---

## Data Structures

### `BinSpec`

```python
@dataclass
class BinSpec:
    edges: list[float]
```

Defines bin boundaries. `n` edges produce `n + 1` bins:
- bin 1: value ≤ edges[0]
- bin 2: edges[0] < value ≤ edges[1]
- …
- bin n+1: value > edges[n-1]

### `RuleTypeConfig`

```python
@dataclass
class RuleTypeConfig:
    season_column: str = "season"
    intensity_bins: BinSpec       # default: edges=[1.0, 5.0]
    duration_bins: BinSpec        # default: edges=[6, 24]
    area_bins: BinSpec | None = None  # omit to skip area component
    intensity_column: str = "mean_intensity"
    duration_column: str = "duration_hours"
    area_column: str = "wet_area_mean"
```

### `ClusterTypeConfig`

```python
@dataclass
class ClusterTypeConfig:
    n_clusters: int = 6
    features: list[str] = ["duration_hours", "mean_intensity",
                           "peak_intensity", "total_volume", "wet_area_mean"]
    random_state: int = 42
```

---

## Input Contract

Expects a `pd.DataFrame` as produced by `EventCatalog.to_dataframe()`:

| Required Column | Used By |
|---|---|
| `season` | Rule-based (season component) |
| `mean_intensity` | Rule-based (intensity bins) |
| `duration_hours` | Rule-based (duration bins), KMeans |
| `wet_area_mean` | Rule-based (optional area bins), KMeans |
| `peak_intensity` | KMeans |
| `total_volume` | KMeans |

## Output Contract (for Downstream `models` Module)

| Output | Format | Key Properties |
|---|---|---|
| Typed catalog | `pd.DataFrame` | Original columns plus `event_type` (str or int) |
| Type definition | JSON via `save_event_type_definition` | Reproducible: contains bin edges or cluster centers |

---

## File Layout

```
states/
├── __init__.py       # Public API exports
├── models.py         # BinSpec, RuleTypeConfig, ClusterTypeConfig
├── rules.py          # assign_event_types_rule_based()
├── cluster.py        # assign_event_types_cluster()
├── persistence.py    # save_event_type_definition()
└── README.md         # This file
```
