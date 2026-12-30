# `rainforge_core.models` — Semi-Markov Event Sequence Model

## Overview

The `models` module fits a semi-Markov model to a typed event sequence and uses
it to generate synthetic event sequences of arbitrary length. This is the core
stochastic engine of RainForge: it learns the temporal structure of precipitation
events (what type follows what, how long each lasts, how long the dry gaps are)
and reproduces it statistically.

### What Is a Semi-Markov Model?

A standard Markov chain models state transitions but assumes each state lasts
exactly one time step. A **semi-Markov** (or Markov renewal) process relaxes
this: each state has its own **sojourn time distribution**, and dry gaps between
events have their own distribution. The model has three components:

1. **Transition matrix** — `P(type_{k+1} | type_k)`: what event type follows?
2. **Duration distributions** — how long does each event type last?
3. **Gap distributions** — how long is the dry period before the next event?

All three are learned from the observed event catalog.

---

## API Reference

### `fit_semi_markov`

```python
fit_semi_markov(
    event_seq: pd.DataFrame,
    config: ModelConfig | None = None,
) -> SemiMarkovModel
```

Estimates all model parameters from a chronologically ordered event catalog.

**Parameters**

| Parameter | Type | Description |
|---|---|---|
| `event_seq` | `pd.DataFrame` | Typed event catalog with at minimum: `event_type`, `start_time`, `end_time`, `duration_hours` (and `month` if conditioning on month) |
| `config` | `ModelConfig`, optional | Controls conditioning, gap mode, minimum event count |

**Returns**: `SemiMarkovModel`.

**Raises**: `ValidationError` — missing columns or fewer than `min_events`.

**What it computes**:

1. Sorts events by `start_time`.
2. Counts pairwise transitions → row-normalized transition matrix.
   Optionally produces 12 per-month matrices.
3. Collects observed `duration_hours` per event type → empirical sample pools.
4. Computes inter-event dry gaps in hours → empirical sample pools (per
   preceding type or global).
5. Computes initial state probabilities from type frequencies.

**Example**

```python
from rainforge_core.models import fit_semi_markov, ModelConfig

model = fit_semi_markov(typed_catalog, ModelConfig(
    condition_on="month",
    gap_mode="per_type",
))
model.save_summary("output/model_summary.json")
```

---

### `sample_event_sequence`

```python
sample_event_sequence(
    model: SemiMarkovModel,
    start_time: str | np.datetime64,
    end_time: str | np.datetime64,
    seed: int = 0,
) -> pd.DataFrame
```

Generates a synthetic event sequence filling a target time window.

**Sampling loop**:

```
cursor = start_time
pick initial state ~ initial_probs
repeat:
    if not first event:
        sample gap ~ gap_distribution[current_state]
        advance cursor by gap
    if cursor >= end_time: stop
    sample duration ~ duration_distribution[current_state]
    emit event (id, type, start, end, duration, gap)
    advance cursor to event end
    sample next_state ~ transition_matrix[current_state, :]
```

**Parameters**

| Parameter | Type | Description |
|---|---|---|
| `model` | `SemiMarkovModel` | Fitted model |
| `start_time` | datetime-like | Start of target window |
| `end_time` | datetime-like | End of target window |
| `seed` | `int` | Random seed for full reproducibility |

**Returns**: `pd.DataFrame` with columns:

| Column | Type | Description |
|---|---|---|
| `event_id` | `int` | Sequential ID starting from 0 |
| `event_type` | `str` | Sampled event type label |
| `start_time` | `datetime64` | Event start |
| `end_time` | `datetime64` | Event end |
| `duration_hours` | `float` | Sampled duration |
| `gap_before_hours` | `float` | Dry gap before this event |

---

### `validate_model`

```python
validate_model(
    model: SemiMarkovModel,
    holdout_seq: pd.DataFrame,
) -> ValidationReport
```

Compares model parameters against a holdout (or training) event sequence.

**Metrics computed**:

| Metric | Description |
|---|---|
| `type_frequency_observed` / `_simulated` | Relative frequency of each event type |
| `duration_mean_observed` / `_simulated` | Mean duration per type |
| `gap_mean_observed` / `_simulated` | Overall mean dry gap |
| `transition_rmse` | RMSE between observed and trained transition matrices |

When validating against the training data itself, `transition_rmse` should be
≈ 0 (sanity check).

---

## Data Structures

### `ModelConfig`

```python
@dataclass
class ModelConfig:
    event_type_column: str = "event_type"
    start_time_column: str = "start_time"
    end_time_column: str = "end_time"
    duration_column: str = "duration_hours"
    condition_on: Literal["month"] | None = None
    gap_mode: Literal["per_type", "global"] = "per_type"
    min_events: int = 3
```

| Field | Default | Description |
|---|---|---|
| `condition_on` | `None` | `"month"` → fit 12 per-month transition matrices plus an unconditional fallback |
| `gap_mode` | `"per_type"` | `"per_type"` → gap distributions keyed by preceding event type; `"global"` → single shared distribution |
| `min_events` | `3` | Raises `ValidationError` if fewer events are provided |

### `SemiMarkovModel`

```python
@dataclass
class SemiMarkovModel:
    states: list[str]                                   # ordered type labels
    transition_matrices: dict[str, np.ndarray]          # "all" or "1".."12"
    duration_distributions: dict[str, EmpiricalDistribution]
    gap_distributions: dict[str, EmpiricalDistribution]
    config: ModelConfig
    initial_probs: np.ndarray
```

Key methods:
- `model.n_states` → number of distinct event types
- `model.state_index(label)` → integer index
- `model.summary()` → JSON-serializable summary dict (no raw data)
- `model.save_summary(path)` → write summary to file
- **`model.save(path)`** → serialize full model to JSON (all raw data)
- **`SemiMarkovModel.load(path)`** → reconstruct model from saved JSON

### Save / Load

The model supports full round-trip serialization to JSON:

```python
# Save after fitting
model.save("output/model.json")

# Load later (no re-fitting needed)
loaded = SemiMarkovModel.load("output/model.json")
synth = sample_event_sequence(loaded, "2025-01-01", "2025-12-31", seed=0)
```

The saved file includes transition matrices, raw distribution samples, config,
and initial probabilities. Same seed on original and loaded model produces
identical samples.

### `EmpiricalDistribution`

```python
@dataclass
class EmpiricalDistribution:
    samples: np.ndarray     # 1-D array of observed values
```

Stores raw observations and resamples with replacement. No parametric
assumptions. Methods: `sample(rng, size)`, `mean()`, `median()`, `to_dict()`,
`to_serializable()`, `from_serializable(data)`.

### `ValidationReport`

```python
@dataclass
class ValidationReport:
    n_observed: int
    n_simulated: int
    type_frequency_observed: dict[str, float]
    type_frequency_simulated: dict[str, float]
    duration_mean_observed: dict[str, float]
    duration_mean_simulated: dict[str, float]
    gap_mean_observed: float
    gap_mean_simulated: float
    transition_rmse: float | None
```

Call `report.to_dict()` for JSON-serializable output.

---

## Model Assumptions & Design Choices

1. **First-order Markov transitions**: `P(type_{k+1} | type_k)` — the next event
   type depends only on the current one, not the full history.

2. **Empirical distributions**: durations and gaps are resampled from observed
   values rather than fitted to parametric families (exponential, gamma, etc.).
   This avoids distributional mis-specification and is robust with small samples.

3. **Independence**: given the current state, duration and gap are sampled
   independently of each other and of the transition.

4. **Optional monthly conditioning**: if enabled, the transition matrix varies by
   calendar month of the *current* event, capturing seasonal patterns. Months
   with < 2 events fall back to a uniform matrix.

5. **Reproducibility**: all randomness flows through `numpy.random.Generator`
   with a user-supplied seed.

---

## Input Contract

| Required Column | Type | Notes |
|---|---|---|
| `event_type` | `str` or `int` | Assigned by `states` module |
| `start_time` | datetime-like | Parsed via `pd.to_datetime` |
| `end_time` | datetime-like | Parsed via `pd.to_datetime` |
| `duration_hours` | numeric | Must be > 0 |
| `month` | `int` (1–12) | Only required if `condition_on="month"` |

The DataFrame must be sorted chronologically (or `fit_semi_markov` will sort it).

## Output Contract (for Downstream Modules)

| Output | Format | Key Properties |
|---|---|---|
| `SemiMarkovModel` | In-memory | Fully self-contained; can generate sequences of any length |
| Model summary | JSON via `save_summary()` | Contains state list, transition matrix stats, distribution stats |
| Sampled sequence | `pd.DataFrame` | Chronological, non-overlapping events with gaps; same schema as training input |
| Validation report | `ValidationReport` / JSON | Quantitative comparison against holdout data |

---

## Typical Workflow

```python
from rainforge_core.models import (
    fit_semi_markov, sample_event_sequence, validate_model, ModelConfig,
)

# 1. Fit
model = fit_semi_markov(typed_catalog, ModelConfig(gap_mode="per_type"))

# 2. Inspect
print(model.summary())
model.save_summary("model_summary.json")

# 3. Sample
synthetic = sample_event_sequence(model, "2025-01-01", "2025-12-31", seed=42)

# 4. Validate
report = validate_model(model, holdout_catalog)
print(f"Transition RMSE: {report.transition_rmse:.4f}")
```

---

## File Layout

```
models/
├── __init__.py     # Public API exports
├── config.py       # ModelConfig
├── types.py        # SemiMarkovModel, EmpiricalDistribution, ValidationReport
├── fit.py          # fit_semi_markov()
├── sample.py       # sample_event_sequence()
├── validate.py     # validate_model()
└── README.md       # This file
```
