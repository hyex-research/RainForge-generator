# RainForge Core — Tests Guide

## Quick Reference

```bash
# Run all tests
pytest packages/core/tests/ -v

# Run tests for a specific module
pytest packages/core/tests/test_io.py -v
pytest packages/core/tests/test_events.py -v
pytest packages/core/tests/test_states.py -v
pytest packages/core/tests/test_models.py -v
pytest packages/core/tests/test_retrieval.py -v
pytest packages/core/tests/test_generation.py -v
pytest packages/core/tests/test_evaluation.py -v
pytest packages/core/tests/test_integration.py -v
pytest packages/core/tests/test_integration_e2e.py -v

# Run a single test by name
pytest packages/core/tests/test_events.py::TestExtractEvents::test_gap_bridging -v

```

---

## Tests

All test files live under `packages/core/tests/` and use **pytest**. Every test
uses synthetic data generated in-memory or written to `tmp_path` — no external
data files are required.

### `test_smoke.py` — Package Health

Verifies that the package and all its subpackages can be imported without error.
This catches broken `__init__.py` files, missing dependencies, or circular
imports.

| Test | What It Verifies |
|---|---|
| `test_core_importable` | `import rainforge_core` succeeds |
| `test_subpackages_importable` | `domain`, `pipelines`, `schemas`, `config`, `io`, `events`, `states`, `models`, `retrieval`, `generation`, `evaluation` are all importable |

---

### `test_io.py` — I/O Module

Tests every public function in `rainforge_core.io` using small synthetic datasets
(24×5×5 by default).

#### `TestLoadDataset` — File Reading

| Test | What It Verifies |
|---|---|
| `test_load_netcdf` | Reads a `.nc` file; output shape and dims are correct |
| `test_load_zarr` | Reads a `.zarr` store; output shape is correct |
| `test_load_with_dim_mapping` | `dims` passed as a `dict` renames source dims to standard names |
| `test_load_with_dim_mapping_object` | `dims` passed as a `DimMapping` dataclass works identically |
| `test_missing_variable_raises` | `KeyError` is raised when the requested variable does not exist |
| `test_unsupported_format_raises` | `ValueError` is raised for non-netCDF/Zarr files (e.g. `.csv`) |

#### `TestNormalizeDataset` — Validation & Normalization

| Test | What It Verifies |
|---|---|
| `test_basic_normalize` | Dims are renamed, variable name is set to `"precip"`, unit is attached |
| `test_duplicate_time_raises` | `ValidationError` when two timesteps share the same value |
| `test_non_3d_raises` | `ValidationError` when data is 2D instead of 3D |
| `test_default_config_passthrough` | Data with standard names passes normalization without explicit config |

#### `TestProfileDataset` — Statistical Summary

| Test | What It Verifies |
|---|---|
| `test_profile_fields` | All `DatasetProfile` fields are populated: shape, dtype, time range, monthly stats, unit |
| `test_profile_with_nans` | `missing_ratio > 0` when the data contains NaN values |

#### `TestSaveProjectDataset` — Zarr Persistence

| Test | What It Verifies |
|---|---|
| `test_save_and_reload` | Zarr store is created on disk; reloaded data is bitwise identical to original |

---

### `test_events.py` — Events Module

Tests event extraction logic using controlled synthetic precipitation arrays.
The helper `_make_precip()` creates a zero-filled array, and `_inject_rain()`
writes a known value into specific hour ranges.

#### `TestSegmentWetRuns` — Low-Level Segmentation

Tests the internal `_segment_wet_runs()` function directly with boolean flag
lists, independent of precipitation data.

| Test | What It Verifies |
|---|---|
| `test_single_run` | A single contiguous wet block is correctly identified |
| `test_two_runs_gap_exceeds` | Two wet blocks separated by a gap > `max_gap` remain separate |
| `test_gap_bridged` | Two wet blocks separated by a gap = `max_gap` are merged |
| `test_empty` | Empty input returns empty output |
| `test_all_dry` | All-dry input returns no runs |

#### `TestExtractEvents` — Event Extraction

| Test | What It Verifies |
|---|---|
| `test_single_event` | A single 6-hour rain block produces exactly 1 event with correct duration and peak |
| `test_two_events_separated` | Two rain blocks 14+ hours apart produce 2 separate events |
| `test_gap_bridging` | Two rain blocks with a 2-hour dry gap are merged into 1 event (hours 2–9 = 8h) |
| `test_short_event_filtered` | A 1-hour event is discarded when `min_duration_hours=3` |
| `test_small_volume_filtered` | A low-intensity event is discarded when `min_total_volume` is set high |
| `test_event_features` | Temporal features (month, season, start_hour) and intensity features are correctly computed |
| `test_catalog_to_dataframe` | `EventCatalog.to_dataframe()` returns a DataFrame with expected columns |

#### `TestLabelEventSeries` — Hourly Labels

| Test | What It Verifies |
|---|---|
| `test_labels_correct` | Event hours get `event_id=0`, non-event hours get `"dry"`; counts match |
| `test_no_events_all_dry` | All-zero precipitation produces all-dry labels |

---

### `test_states.py` — States Module

Tests both event type assignment strategies using synthetic event catalogs
generated by `_make_catalog()` (30 events with random features, fixed seed).

#### `TestRuleBased` — Rule-Based Binning

| Test | What It Verifies |
|---|---|
| `test_labels_generated` | `event_type` column is present; every label starts with the correct season |
| `test_label_format_without_area` | Labels have exactly 3 parts: `SEASON_intN_durN` |
| `test_label_format_with_area` | When area bins are enabled, labels have 4 parts: `SEASON_intN_durN_areaN` |
| `test_boundary_values` | Values exactly on bin edges fall into the expected bin (≤ semantics) |
| `test_custom_bins` | Non-default bin edges (4 bins each) produce labels with correct prefixes |
| `test_missing_column_raises` | `ValidationError` when required columns are absent |
| `test_original_not_mutated` | Input DataFrame is not modified in place |

#### `TestCluster` — KMeans Clustering

| Test | What It Verifies |
|---|---|
| `test_labels_generated` | `event_type` column contains integers in `0..n_clusters-1` |
| `test_cluster_count` | Summary reports the requested number of clusters |
| `test_summary_structure` | Each cluster entry has `cluster_id`, `count`, and `center` dict |
| `test_cluster_counts_sum` | Per-cluster counts sum to `len(catalog)` |
| `test_missing_feature_raises` | `ValidationError` when a feature column is missing |
| `test_small_sample` | KMeans works when `n_samples == n_clusters` (edge case) |
| `test_original_not_mutated` | Input DataFrame is not modified in place |

---

### `test_models.py` — Models Module

Tests the semi-Markov model lifecycle: fit → sample → validate. Uses
`_make_event_seq()` which generates a synthetic catalog of 50 events with random
types, durations, and gaps (deterministic seed).

#### `TestFitSemiMarkov` — Model Fitting

| Test | What It Verifies |
|---|---|
| `test_basic_fit` | Returns a `SemiMarkovModel` with 3 states and an `"all"` transition matrix |
| `test_transition_matrix_rows_sum_to_one` | Every row of the transition matrix sums to 1.0 |
| `test_transition_matrix_correct_small` | A deterministic 4-event A→B→A→B sequence produces P(A→B)=1.0 and P(B→A)=1.0 |
| `test_monthly_conditioning` | With `condition_on="month"`, per-month matrices `"1"`.."12"` plus `"all"` are present |
| `test_global_gap_mode` | With `gap_mode="global"`, gap distributions have a single `"__global__"` key |
| `test_duration_distributions_populated` | Every state has a non-empty duration sample pool |
| `test_missing_column_raises` | `ValidationError` when required columns are missing |
| `test_too_few_events_raises` | `ValidationError` when fewer than `min_events` are provided |

#### `TestSampleEventSequence` — Sequence Sampling

| Test | What It Verifies |
|---|---|
| `test_basic_sampling` | Returns a non-empty DataFrame with all required columns |
| `test_time_monotonically_increasing` | `start_time` is strictly monotonically increasing |
| `test_covers_target_period` | Sampled events reach at least halfway through the target window |
| `test_reproducibility` | Same seed produces identical output |
| `test_different_seeds_differ` | Different seeds produce different event type sequences |
| `test_sampled_types_are_valid` | All sampled `event_type` values are in `model.states` |

#### `TestValidateModel` — Model Validation

| Test | What It Verifies |
|---|---|
| `test_basic_validation` | Self-validation produces `transition_rmse ≈ 0` |
| `test_report_to_dict` | `to_dict()` returns a dict with expected keys |

#### `TestSaveLoad` — Model Serialization

| Test | What It Verifies |
|---|---|
| `test_round_trip` | Save → load produces identical states, matrices, distributions, probs |
| `test_loaded_model_can_sample` | Loaded model generates valid events with correct types |
| `test_round_trip_reproducible` | Same seed on original and loaded model produces identical samples |

---

### `test_retrieval.py` — Retrieval Module

Tests the two-stage retrieval pipeline with cascading fallback using a synthetic
40-event catalog with 3 event types and randomized features (fixed seed).

#### `TestBuildIndex` — Index Construction

| Test | What It Verifies |
|---|---|
| `test_basic` | Returns a `RetrievalIndex` with correct event count and feature matrix shape |
| `test_custom_features` | Restricting to 2 features produces a (N, 2) feature matrix |
| `test_missing_column_raises` | `ValidationError` when catalog lacks required feature columns |
| `test_feature_weights` | Custom `feature_weights` produce higher normalized weight for emphasized features |

#### `TestRetrieve` — Two-Stage Retrieval

| Test | What It Verifies |
|---|---|
| `test_top_k_count` | Returns exactly `top_k` results when enough candidates exist |
| `test_distance_sorted` | Results are sorted by ascending `_distance` |
| `test_event_type_filter` | With `match_event_type=True`, all results share the token's event type |
| `test_month_window_filter` | With `month_window=1` and token month=7, results are in months 6/7/8 only |
| `test_month_window_circular` | December token with `month_window=1` matches months 11/12/1 (circular) |
| `test_duration_window_filter` | With `duration_window=5.0`, all results are within ±5h of the token |
| `test_no_candidates_returns_empty_without_fallback` | With `fallback=False`, non-existent type returns empty DataFrame |
| `test_fallback_always_returns_results` | With `fallback=True`, impossible filters still produce results via cascading relaxation |
| `test_fallback_level_0_when_strict_matches` | Strict filter success → `_fallback_level` is 0 for all rows |
| `test_top_k_larger_than_candidates` | Requesting more than available returns all candidates without error |

#### `TestSelectBestMatch` — Winner Selection

| Test | What It Verifies |
|---|---|
| `test_nearest` | `"nearest"` strategy returns the candidate with lowest distance |
| `test_weighted_random_reproducible` | Same seed produces same selection |
| `test_empty_candidates_raises` | `ValidationError` when candidate set is empty |
| `test_invalid_strategy_raises` | `ValueError` for unrecognized strategy name |

---

### `test_generation.py` — Generation Module

Tests event instantiation, stitching, and postprocessing using synthetic event
slices saved to `tmp_path`.

#### `TestInstantiateEvent` — Load, Stretch, Scale

| Test | What It Verifies |
|---|---|
| `test_load_and_return` | Loads a Zarr slice and returns correct shape/values |
| `test_temporal_stretch` | 6h event stretched to 12h has 12 timesteps |
| `test_temporal_compress` | 12h event compressed to 4h has 4 timesteps |
| `test_intensity_scaling_nonneg` | Scaled values are non-negative and match target mean |
| `test_missing_event_raises` | `ValidationError` for unknown event ID |
| `test_identity_transform` | No-op transform returns identical data |

#### `TestTemporalResample` — Internal Resampling

| Test | What It Verifies |
|---|---|
| `test_same_length` | Same source/target length returns unchanged |
| `test_double` | Doubling length preserves values (nearest-neighbour) |

#### `TestIntensityScale` — Internal Scaling

| Test | What It Verifies |
|---|---|
| `test_scales_correctly` | Output mean matches target |
| `test_zero_source_unchanged` | All-zero input stays zero |
| `test_none_target_unchanged` | `None` target returns input unchanged |

#### `TestStitchEvents` — Multi-Event Stitching

| Test | What It Verifies |
|---|---|
| `test_basic_stitch` | Two events with a gap: events have correct values, gap is zero |
| `test_time_axis_continuous` | Output time axis has uniform hourly spacing |
| `test_dry_gap_is_zero` | Hours before the first event are all zero |

#### `TestPostprocess` — Postprocessing

| Test | What It Verifies |
|---|---|
| `test_clip_negative` | Negative values are clipped to 0 |
| `test_small_values_zeroed` | Near-zero values below threshold become exactly 0 |
| `test_clip_max` | Upper clip limit is enforced |

---

### `test_evaluation.py` — Evaluation Module

Tests all evaluation metrics and report generation using synthetic obs/sim cubes
(200+ timesteps, 4×5 grid) and synthetic event catalogs.

#### `TestHelpers` — Low-Level Helpers

| Test | What It Verifies |
|---|---|
| `test_wet_fraction` | Computed wet fraction is within expected range |
| `test_wet_fraction_all_dry` | All-zero data returns 0.0 |
| `test_spell_lengths_basic` | Known sequence `[F,T,T,F,F,F,T,F]` → wet=[2,1], dry=[1,3,1] |
| `test_spell_lengths_empty` | Empty input returns empty arrays |
| `test_domain_spell_lengths` | Domain-level spells produce non-empty wet/dry arrays |
| `test_histogram_data` | Returns dict with `bin_centers` and `values` of correct length |
| `test_monthly_mean` | Returns 12 monthly values for all months |
| `test_acf_domain_mean` | ACF has length max_lag+1, acf[0]=1.0, later lags are smaller |

#### `TestDistributionMetrics` — Distribution Comparison

| Test | What It Verifies |
|---|---|
| `test_all_keys_present` | Output contains all 7 expected metric keys |
| `test_wet_fraction_structure` | obs/sim values are in [0, 1] |
| `test_acf_structure` | ACF arrays have correct length |

#### `TestEventMetrics` — Event-Level Comparison

| Test | What It Verifies |
|---|---|
| `test_all_keys_present` | duration/volume histograms, counts, seasonal fraction present |
| `test_event_count` | Counts match input catalog lengths |
| `test_summary_fields` | Summary contains mean, median, std, min, max, count |

#### `TestSpatialMetrics` — Spatial Field Comparison

| Test | What It Verifies |
|---|---|
| `test_field_shapes` | Mean/variance fields have (ny, nx) shape |
| `test_spatial_corr_structure` | Correlation curve has distance_km, obs, sim arrays of same length |

#### `TestBuildReport` — Report Assembly

| Test | What It Verifies |
|---|---|
| `test_report_structure` | Report contains metrics dict and chart entries |
| `test_chart_types` | Each chart has correct `type` field (scalar/histogram/bar/line) |
| `test_save` | `report.save()` writes JSON files to disk |

---

### `test_integration.py` — Cross-Module Integration (io → events)

Runs the full `io → events` pipeline on a single synthetic netCDF file with a
**known event layout** (documented in `_make_synthetic_nc` docstring):

```
Hours  0–9:   dry
Hours 10–24:  event A  (15 h, moderate rain)
Hours 25–30:  dry gap  (6 h, exceeds max_gap=2 → splits)
Hours 31–38:  event B  (8 h, heavy rain)
Hours 39–40:  dry gap  (2 h, within max_gap=2 → bridged)
Hours 41–46:  event B continued  (6 h)
Hours 47–99:  dry
```

| Test | What It Verifies |
|---|---|
| `test_full_pipeline` | Complete chain: load → normalize → profile → extract → label → store. Asserts: 2 events found; durations are 15h and 16h; features populated; labels sum to 31 event hours; Zarr slices exist and contain `"precip"` |
| `test_wrong_dims_raises_validation_error` | `extract_events` rejects a DataArray with dims `(time, lat, lon)` instead of `(time, y, x)` |
| `test_shared_validation_error_is_same_class` | `io.ValidationError` and `events.ValidationError` are the same class |

---

### `test_integration_e2e.py` — Full Pipeline Integration

Runs every module in sequence on a single synthetic netCDF (200 hours, 4×4 grid,
3 known events) and validates all artifacts.

| Test | What It Verifies |
|---|---|
| `test_full_chain` | Complete 7-step chain: io → events (3 events found) → states (typed) → models (fitted, sampled) → retrieval (all tokens matched) → generation (cube has correct hours, hourly time axis, dry gaps, non-negative) → evaluation (metrics computed, chart files saved) |

---


## Test Data Strategy

| Context | Data Source | Rationale |
|---|---|---|
| Unit tests | In-memory synthetic arrays / DataFrames | Fast, deterministic, no file I/O dependency |
| Integration tests | Synthetic netCDF written to `tmp_path` | Tests file round-trip without needing real data |
| Demos | Real `data/demo_subset.nc` or self-generated synthetic | Shows realistic output; acceptable to require data on disk |

All synthetic data helpers use **fixed random seeds** (`default_rng(42)`, `99`,
`123`, etc.) so results are reproducible.

---

## Adding Tests for New Modules

When implementing a new module (e.g. `generation`, `evaluation`), follow this
pattern:

### 1. Create the unit test file

```
packages/core/tests/test_<module>.py
```

Follow the existing conventions:
- Module docstring explaining scope
- Helper functions prefixed with `_` for synthetic data creation
- Test classes grouped by the function under test: `class TestFunctionName`
- Use `tmp_path` fixture for any file I/O
- Use deterministic random seeds

### 2. Add integration tests

If the new module consumes output from an earlier module, add a test class to
`test_integration.py` (or create `test_integration_<scope>.py` if it grows
large):

```python
class TestGenerationPipeline:
    def test_full_pipeline(self, tmp_path):
        # Build inputs using upstream modules
        ...
        # Run the new module
        ...
        # Assert outputs
        ...
```

### 3. Create a demo script

```
examples/<module>_demo/demo.py
```

- Use the real demo dataset when appropriate
- Print step-by-step progress with numbered tags (`[1/N]`, `[2/N]`, ...)
- Save output files for manual inspection
- Keep the script self-contained and runnable with a single command

### 4. Update this document

Add a new section for the test file and demo under the appropriate heading,
following the table format used above.

---

## Current Coverage Summary

| Module | Unit Tests | Integration Tests | Demo |
|---|---|---|---|
| Package health | `test_smoke.py` (2) | — | — |
| `io` | `test_io.py` (13) | `test_integration.py` (3) | `io_demo/` |
| `events` | `test_events.py` (14) | `test_integration.py` (3) | `events_demo/` |
| `states` | `test_states.py` (14) | — | `states_demo/` |
| `models` | `test_models.py` (19) | — | `models_demo/` |
| `retrieval` | `test_retrieval.py` (18) | — | `retrieval_demo/` |
| `generation` | `test_generation.py` (17) | — | `generation_demo/` |
| `evaluation` | `test_evaluation.py` (19) | — | `evaluation_demo/` |
| `io` + `events` | — | `test_integration.py` (3) | `core_pipeline_demo/` |
| **Full pipeline** | — | `test_integration_e2e.py` (1) | `end_to_end_demo/` |
