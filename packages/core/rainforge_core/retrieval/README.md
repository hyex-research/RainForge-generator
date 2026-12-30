# `rainforge_core.retrieval` — Historical Event Retrieval

## Overview

The `retrieval` module bridges stochastic generation and real precipitation
fields. After the `models` module samples an abstract event sequence (type,
duration, gap), retrieval finds the most similar **historical event** for each
generated token so that its actual spatial precipitation field can be reused.

The approach is a two-stage **filter-then-rank** pipeline:

1. **Stage 1 — Discrete filtering**: narrow the candidate pool using cheap
   exact-match or windowed conditions (event type, month, duration).
2. **Stage 2 — Continuous ranking**: rank survivors by weighted standardized
   Euclidean distance over numeric features, return the top-k.

A final selection step picks one winner from the ranked candidates, either
deterministically (nearest) or stochastically (weighted random).

---

## API Reference

### `build_retrieval_index`

```python
build_retrieval_index(
    catalog: pd.DataFrame,
    config: RetrievalConfig | None = None,
) -> RetrievalIndex
```

Pre-computes the standardized feature matrix and normalization parameters from
the historical catalog. This is done once and reused across all queries.

**Parameters**

| Parameter | Type | Description |
|---|---|---|
| `catalog` | `pd.DataFrame` | Historical typed event catalog |
| `config` | `RetrievalConfig`, optional | Feature list, filter settings, weights |

**Returns**: `RetrievalIndex`.

**Raises**: `ValidationError` — if required feature columns are missing.

**Example**

```python
from rainforge_core.retrieval import build_retrieval_index, RetrievalConfig

index = build_retrieval_index(catalog_df, RetrievalConfig(
    match_event_type=True,
    month_window=1,
    feature_weights={"duration_hours": 2.0, "mean_intensity": 2.0},
))
```

---

### `retrieve_similar_events`

```python
retrieve_similar_events(
    token: pd.Series,
    index: RetrievalIndex,
    top_k: int = 10,
    fallback: bool = True,
) -> pd.DataFrame
```

The main query function. Filters the catalog, computes distances, and returns
the closest matches. With ``fallback=True`` (default), uses **cascading
relaxation** to guarantee results even when strict filters match nothing:

| Level | Filters Applied | When Used |
|---|---|---|
| 0 | All configured (event_type + month + duration) | Strict match found |
| 1 | event_type + month ±3 | Strict match empty |
| 2 | month ±3 only (no type constraint) | Level 1 empty |
| 3 | No filters (rank full catalog) | Level 2 empty |

The returned DataFrame includes a ``_fallback_level`` column indicating which
level produced the result.

**Parameters**

| Parameter | Type | Description |
|---|---|---|
| `token` | `pd.Series` | Generated event token (must contain feature columns and optionally `event_type`, `month`, `duration_hours` for filtering) |
| `index` | `RetrievalIndex` | Pre-built index |
| `top_k` | `int` | Maximum number of candidates to return |

**Returns**: a `pd.DataFrame` with all catalog columns plus `_distance`, sorted
ascending by distance. Returns an empty DataFrame (with correct columns) if no
candidates survive filtering.

---

### `select_best_match`

```python
select_best_match(
    candidates: pd.DataFrame,
    strategy: str = "nearest",
    seed: int | None = None,
) -> pd.Series
```

Picks a single winner from the ranked candidate set.

**Strategies**

| Strategy | Behavior |
|---|---|
| `"nearest"` | Deterministic — always returns rank 1 (lowest distance) |
| `"weighted_random"` | Stochastic — samples with probability ∝ 1/distance, controlled by `seed` |

**Parameters**

| Parameter | Type | Description |
|---|---|---|
| `candidates` | `pd.DataFrame` | Output of `retrieve_similar_events` (must contain `_distance`) |
| `strategy` | `str` | `"nearest"` or `"weighted_random"` |
| `seed` | `int`, optional | Random seed for `"weighted_random"` |

**Returns**: `pd.Series` — the selected row.

**Raises**:
- `ValidationError` — if `candidates` is empty
- `ValueError` — if `strategy` is unrecognized

---

## Data Structures

### `RetrievalConfig`

```python
@dataclass
class RetrievalConfig:
    # Stage 1: discrete filtering
    match_event_type: bool = True
    month_window: int | None = 1        # ± months (circular)
    duration_window: float | None = None # ± hours

    # Stage 2: continuous distance
    features: list[str] = [
        "duration_hours", "total_volume", "peak_intensity",
        "mean_intensity", "wet_area_mean",
    ]
    feature_weights: dict[str, float] | None = None

    # Column names
    event_type_column: str = "event_type"
    month_column: str = "month"
    duration_column: str = "duration_hours"
    event_id_column: str = "event_id"
```

| Field | Default | Description |
|---|---|---|
| `match_event_type` | `True` | Require exact event type match in Stage 1 |
| `month_window` | `1` | Circular month distance ≤ this passes Stage 1. `None` disables. Dec↔Jan = 1. |
| `duration_window` | `None` | Absolute duration difference ≤ this passes Stage 1. `None` disables. |
| `features` | 5 features | Columns used in Stage 2 distance computation |
| `feature_weights` | `None` | Per-feature importance. `None` = equal weights. Weights are normalized internally. |

### `RetrievalIndex`

```python
@dataclass
class RetrievalIndex:
    catalog: pd.DataFrame       # full historical catalog
    config: RetrievalConfig
    feature_matrix: np.ndarray  # (N, F) z-score standardized
    means: np.ndarray           # (F,) feature means
    stds: np.ndarray            # (F,) feature standard deviations
    weights: np.ndarray         # (F,) normalized weights
```

- `index.n_events` — number of events in the catalog
- Pre-computed standardization avoids recomputing statistics on every query

---

## Retrieval Algorithm

### Stage 1 — Discrete Filtering

Applied sequentially; each filter is independently optional:

```
candidates = full catalog
if match_event_type:
    candidates &= event_type == token.event_type
if month_window is not None:
    candidates &= circular_month_dist(month, token.month) <= month_window
if duration_window is not None:
    candidates &= |duration - token.duration| <= duration_window
```

**Circular month distance**: `min(|a - b|, 12 - |a - b|)`, so Dec↔Jan = 1,
Jun↔Dec = 6.

### Stage 2 — Weighted Standardized Euclidean Distance

For each surviving candidate:

```
d = sqrt( Σ_i  w_i · ( (x_i - μ_i)/σ_i  -  (t_i - μ_i)/σ_i )² )
```

Where:
- `x_i` = candidate feature value, `t_i` = token feature value
- `μ_i`, `σ_i` = mean and std from the full catalog (computed at index build time)
- `w_i` = normalized weight for feature `i`

Z-score standardization ensures features on different scales (e.g. duration in
hours vs. volume in mm·cells) contribute proportionally. Custom weights let
domain experts emphasize certain features.

### Selection

From the top-k ranked candidates:
- **nearest**: pick rank 1 (deterministic, reproducible)
- **weighted_random**: sample ∝ 1/(distance + ε), adding diversity while still
  favoring closer matches

---

## Input Contract

### Token (query)

A `pd.Series` with at least the feature columns listed in `config.features`.
Optionally includes `event_type`, `month`, `duration_hours` for Stage 1
filtering. Typically produced by `models.sample_event_sequence` and enriched
with target features.

### Catalog (historical events)

A `pd.DataFrame` as produced by `states.assign_event_types_*`, containing:

| Required Column | Used By |
|---|---|
| Feature columns from `config.features` | Index build + Stage 2 distance |
| `event_type` | Stage 1 filtering (if `match_event_type=True`) |
| `month` | Stage 1 filtering (if `month_window` set) |
| `duration_hours` | Stage 1 filtering (if `duration_window` set) |
| `event_id` | Identifying the matched historical event |

## Output Contract

| Output | Format | Key Properties |
|---|---|---|
| Candidate set | `pd.DataFrame` with `_distance` column | Sorted ascending by distance; at most `top_k` rows |
| Best match | `pd.Series` | Single row from candidates, includes `event_id` for linking back to event slices |

---

## Typical Workflow

```python
from rainforge_core.retrieval import (
    build_retrieval_index, retrieve_similar_events, select_best_match,
    RetrievalConfig,
)

# 1. Build index from historical catalog (once)
index = build_retrieval_index(historical_catalog, RetrievalConfig(
    match_event_type=True,
    month_window=1,
    feature_weights={"duration_hours": 2.0},
))

# 2. For each generated token, retrieve candidates
for _, token in sampled_sequence.iterrows():
    candidates = retrieve_similar_events(token, index, top_k=5)
    if len(candidates) > 0:
        best = select_best_match(candidates, strategy="nearest")
        matched_event_id = best["event_id"]
        # → load spatial field from event store using matched_event_id
```

---

## Current Limitations

1. **Linear scan**: Stage 2 computes distances against all Stage 1 survivors
   via brute-force NumPy. O(n·f) per query — fast for <10k events, would need
   an ANN index (e.g. FAISS) for larger catalogs.
2. **No spatial awareness**: distance is computed over scalar summary features
   only. Two events with identical statistics but very different spatial
   patterns would rank equally.
3. **Independent queries**: each token is retrieved independently. Adjacent
   generated events are not constrained for spatial/temporal continuity.
4. **Static index**: standardization parameters are fixed at build time. If the
   catalog grows, the index must be rebuilt.

> **Note**: The cascading fallback (levels 0–3) was added to guarantee 100%
> retrieval coverage. On the demo dataset (147 historical events, 45 tokens),
> coverage improved from 51% (23/45) to 100% (level 0: 23, level 1: 11,
> level 2: 11).

---

## File Layout

```
retrieval/
├── __init__.py     # Public API exports
├── models.py       # RetrievalConfig
├── index.py        # RetrievalIndex, build_retrieval_index()
├── retrieve.py     # retrieve_similar_events(), filtering & distance logic
├── select.py       # select_best_match()
└── README.md       # This file
```
