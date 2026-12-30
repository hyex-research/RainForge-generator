# `rainforge_core.evaluation` — Statistical Evaluation

## Overview

The `evaluation` module compares observed and simulated precipitation fields
across three categories of metrics: **distribution** (temporal statistics),
**event** (event-catalog comparison), and **spatial** (field-level patterns).

All metrics are returned as plain dicts. A `build_evaluation_report()` function
assembles them into an `EvaluationReport` that can save both raw metrics and
frontend-friendly chart JSON files.

---

## API Reference

### `compute_distribution_metrics`

```python
compute_distribution_metrics(
    obs: xr.DataArray,
    sim: xr.DataArray,
    threshold: float = 0.1,
    acf_max_lag: int = 72,
) -> dict
```

Compares hourly precipitation distributions:

| Metric | Key | Description |
|---|---|---|
| Wet fraction | `wet_fraction` | Fraction of all cells exceeding threshold |
| Hourly histogram | `hourly_histogram` | Probability density of wet-hour intensities |
| Dry spell lengths | `dry_spell_histogram` | Distribution of consecutive dry timesteps |
| Wet spell lengths | `wet_spell_histogram` | Distribution of consecutive wet timesteps |
| Monthly climatology | `monthly_climatology` | Domain-mean precipitation by calendar month |
| ACF intensity | `acf_intensity` | Autocorrelation of domain-mean intensity |
| ACF occurrence | `acf_occurrence` | Autocorrelation of domain-mean wet/dry flag |

---

### `compute_event_metrics`

```python
compute_event_metrics(
    obs_catalog: pd.DataFrame,
    sim_catalog: pd.DataFrame,
) -> dict
```

Compares event catalogs:

| Metric | Key | Description |
|---|---|---|
| Duration histogram | `duration_histogram` | Event duration distribution |
| Volume histogram | `volume_histogram` | Event total-volume distribution |
| Duration summary | `duration_summary` | mean, median, std, min, max |
| Volume summary | `volume_summary` | mean, median, std, min, max |
| Event count | `event_count` | Number of events |
| Seasonal fraction | `seasonal_fraction` | Per-season event proportions |

---

### `compute_spatial_metrics`

```python
compute_spatial_metrics(
    obs: xr.DataArray,
    sim: xr.DataArray,
    dist_bins_km: np.ndarray | None = None,
) -> dict
```

Compares spatial patterns:

| Metric | Key | Description |
|---|---|---|
| Mean field | `mean_field` | Temporal mean at each (y, x) |
| Variance field | `variance_field` | Temporal variance at each (y, x) |
| Spatial correlation | `spatial_correlation` | Pearson r vs distance curve |

---

### `build_evaluation_report`

```python
build_evaluation_report(
    distribution: dict | None = None,
    event: dict | None = None,
    spatial: dict | None = None,
) -> EvaluationReport
```

Assembles metric dicts into an `EvaluationReport` with chart-ready JSON.

---

## Chart JSON Format

Each `chart_*.json` has a `type` field for frontend rendering:

| Type | Structure | Frontend Component |
|---|---|---|
| `scalar` | `{items: [{label, obs, sim}]}` | Stat card |
| `histogram` | `{series: [{name, bin_centers, values}]}` | Bar chart |
| `line` | `{xAxis: {label, data}, series: [{name, data}]}` | Line chart |
| `bar` | `{categories, series: [{name, data}]}` | Grouped bar |
| `heatmap` | `{y, x, obs: 2D, sim: 2D}` | Heatmap pair |

All series use `name: "Observed"` or `"Simulated"` for consistent legend
mapping.

---

## Helper Functions

Exported from `evaluation.helpers` (available for direct use):

| Function | Description |
|---|---|
| `wet_mask(da, threshold)` | Boolean wet/dry mask |
| `wet_fraction(da, threshold)` | Scalar wet fraction |
| `spell_lengths(wet_series)` | Wet/dry spell length arrays from 1-D bool |
| `domain_spell_lengths(da, threshold)` | Domain-level spell lengths |
| `histogram_data(values, bins)` | Chart-ready histogram dict |
| `monthly_mean(da)` | Monthly domain-mean values |
| `acf_domain_mean(da, max_lag)` | Autocorrelation function |
| `spatial_correlation_vs_distance(da)` | Correlation vs distance curve |

---

## File Layout

```
evaluation/
├── __init__.py         # Public API exports
├── models.py           # EvaluationReport
├── helpers.py          # wet_mask, spell_lengths, histogram, ACF, spatial corr
├── distribution.py     # compute_distribution_metrics()
├── event_metrics.py    # compute_event_metrics()
├── spatial.py          # compute_spatial_metrics()
├── report.py           # build_evaluation_report(), chart JSON builders
└── README.md           # This file
```
