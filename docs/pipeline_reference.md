# YAML pipeline reference (`scripts/run_pipeline.py`)

This is the reference of the single-file pipeline (Workflow B of the
[user guide](user_guide.md)): how to run it on your own record, every output file,
the provenance record, and every configuration switch. Installation is in the user
guide, Sect. 3. The configuration evaluated in the paper is the project-and-ensemble
workflow (user guide, Sect. 5), whose defaults are the v1.0 configuration; it
conditions the semi-Markov model on the calendar month (`condition_on: month`).
`scripts/pipeline_config.example.yaml` documents every key with a comment.

The pipeline runs seven steps, plus one optional extreme-value step:

```text
IO  →  event extraction  →  state assignment  →  semi-Markov fit  →  sample + retrieval  →  generation  →  evaluation   [→ areal-extreme extrapolation]
```

## 1. Dataset requirements


Prepare your precipitation dataset. It **must** satisfy:

| Aspect | Requirement |
|---|---|
| File format | netCDF (`.nc` / `.nc4`) or Zarr directory |
| Dimensions | Exactly 3D: (time, y, x) |
| Time resolution | Hourly |
| Time axis | Strictly monotonically increasing, no duplicate timestamps |
| Values | Floating-point precipitation **rate** (e.g. mm/h), not accumulation |

Before running, make sure you know:

1. The **absolute path** of the data file (e.g. `/data/era5_precip_2020.nc`)
2. The **variable name** for precipitation inside the file (e.g. `tp`, `precipitation`, `rainfall`, `pr`, ...)
3. The **actual dimension names** in the file (the defaults are `time/y/x`, but yours might be `lat/lon`, `latitude/longitude`, `t`, ...)
4. The data **unit** (typically `mm/h`)

> If you're not sure about variable or dimension names, inspect the file with:
>
> ```bash
> python -c "import xarray as xr; print(xr.open_dataset('/your/file.nc'))"
> ```


---

## 2. How to run

### Step 1: Copy the config template

```bash
cp scripts/pipeline_config.example.yaml my_run.yaml
```

### Step 2: Edit `my_run.yaml`

Open `my_run.yaml` in any text editor. **At minimum**, change the fields below. Leave everything else at its default value for the first run.

| Field | What to put | Example |
|---|---|---|
| `input.path` | **Absolute** path to the data file | `/data/era5_precip.nc` |
| `input.variable` | Precipitation variable name in the file | `tp` |
| `input.dims.time` / `y` / `x` | Actual dimension names in the file | `time` / `latitude` / `longitude` |
| `input.units` | Data unit | `mm/h` |
| `output.dir` | Output directory (**use a separate directory per dataset**) | `./output/era5_run_001` |
| `generation.start_time` | Start of the time window to generate (ISO format) | `"2025-01-01"` |
| `generation.end_time` | End of the time window to generate | `"2025-12-31T23:00"` |
| `evaluation.obs_window.start` | Start of the **historical window to compare against** | `"2020-01-01"` |
| `evaluation.obs_window.end` | End of the historical window to compare against | `"2020-12-31T23:00"` |

> **Important — How to choose the comparison window?**
> The evaluation step compares the synthetic cube against the real data window specified by `obs_window`. For a fair comparison:
>
> - Use **windows of the same length** (e.g. both one year, or both July–September).
> - **Align the calendar months** between the two windows (if you generate July–September, compare against historical July–September — never against January–March).
> - `obs_window` must fall **within the dataset's time range**; otherwise the evaluation step will fail.

### Step 3: Run

```bash
python scripts/run_pipeline.py --config my_run.yaml
```

Or override the output directory on the command line:

```bash
python scripts/run_pipeline.py -c my_run.yaml -o /tmp/test_output
```

### Step 4: Watch the progress

The terminal prints each step as it runs:

```text
[1/7] IO: shape=(8784, 8, 12), 2020-01-01T00:00:00 -> 2020-12-31T23:00:00
[2/7] Events: 147 events extracted, 147 slices saved
[3/7] States: 13 distinct event types
[4/7] Model: 13 states fitted, transition_rmse=0.0
[5/7] Sampled 45 synthetic events
[5/7] Retrieval: 45/45 matched, fallback_levels={0: 23, 1: 11, 2: 11}
[6/7] Generation: cube shape=(2208, 8, 12), wet=490h/2208h, mean=0.0437
[7/7] Evaluation: 14 charts written to .../evaluation
Pipeline completed successfully.
```

The final line **`Pipeline completed successfully.`** confirms success.

If the pipeline fails at some step, the last lines will say `Pipeline FAILED:` followed by a full traceback. The same information is written to `output.dir/pipeline.log`.

---

## 3. Output artifacts

On a successful run, `output.dir` will contain:

```text
output.dir/
├── pipeline.log                    ★ Full run log (everything printed to the terminal)
├── pipeline_summary.json           ★ Machine-readable summary: counts, shapes, status per step
├── provenance.json                 ★ Complete reproducibility record (see §3.1)
├── PROVENANCE.md                   ★ The same record, human-readable
├── config_used.yaml                  Copy of the config actually used (auto-saved)
│
├── profile.json                      Dataset profile (shape, time range, monthly stats)
├── normalized/normalized.zarr/       Normalized Zarr (time, y, x)
│
├── event_catalog.csv / .parquet      Event catalog (one row per event + 12 features)
├── event_catalog_typed.csv           Same, with the event_type column added
├── event_type_definition.json        Event type definition (bin edges or cluster centers)
├── hourly_labels.csv                 Per-hour dry / event_id labels
├── event_slices/                     Per-event Zarr slices
│
├── model.json                        Full semi-Markov model (reloadable)
├── model_summary.json                Model summary
├── transition_matrix.csv             State transition matrix
├── model_validation.json             Model self-validation report
│
├── sampled_sequence.csv              Sampled synthetic event sequence
├── retrieval_matches.csv             Historical event_id matched for each synthetic token
├── transform_stats.json              How much the retrieved analogs were actually altered
├── transform_records.csv             One row per token: duration ratio, alpha, clipped?
├── generated_cube.nc              ★ Final synthetic precipitation cube (time, y, x)
│
└── evaluation/                    ★ Evaluation results
    ├── metrics.json                  Raw metric values
    └── chart_*.json                  14 comparison charts (histograms, ACF, spatial fields, ...)
```

The items marked `★` are the main products of a run.

**In ensemble mode** (`generation.members > 1`) the `evaluation/` directory instead contains:

```text
evaluation/
├── ensemble_metrics.json     ★ Ensemble bands vs the full observed climatology
├── report.md                   Human-readable summary
└── figures/                    Band plots (climatology, intensity, spatial, extremes, ...)
```

**If the areal-extreme step is enabled** (`areal_evt.enabled: true`), the output directory also contains:

```text
├── areal_evt.json                 ★ POT return levels + bootstrap CI + threshold sweep + design-set summary
├── areal_evt_templates_<T>yr.npz    24-h depth maps of the T-year design templates (+ grid, source ids)
├── areal_evt_templates_<T>yr.csv    one row per template: source event, symmetry, deformation, shift (cells, km, degrees), factor, peak cell, centroid
└── areal_evt_fields_<T>yr/          hourly field of every template (template_NN.nc; write_fields: true)
```

Every run also writes `transform_stats.json` (how the retrieved fields were used: transform statistics, distinct and effective number of source storms behind the tail tokens, self-match rate, shift statistics with the median shift, reach and filled share, symmetry counts and deformation statistics) and `transform_records.csv` (one row per token, including its symmetry, deformation amplitude, shift and multiplier range when the tail rule is on).

### 3.1 Provenance and reproducibility audit trail

Every run writes `provenance.json` (machine-readable, stable schema, safe to diff between
runs) and `PROVENANCE.md` (the same record rendered for a human reader). Together they are
meant to let a different person on a different machine reconstruct the run, and to give an
accountable audit trail when synthetic data feed a scientific, operational or policy
analysis. The record covers:

| Section | Contents |
|---|---|
| `run` | Run id, full command line, working and output directories, start/end time, duration, status |
| `code` | Git commit, branch, `describe`, remote, **whether the working tree was dirty**, and which files were uncommitted |
| `environment` | Host, OS, CPU count, Python version and interpreter path, conda environment, and the versions of numpy / pandas / xarray / scipy / scikit-learn / zarr / netCDF4 / dask / matplotlib / pyyaml / pyarrow |
| `inputs` | Every input file with size, mtime and **SHA-256**, plus the dataset identity you declare under `input.dataset` (product, version, DOI, provider, bounding box, period, notes) |
| `preprocessing` | Dimension renaming, declared units, resulting shape, time range and missing-data ratio |
| `configuration` | The config **as given**, and the **fully resolved** parameter set for every step — including the defaults your config did not write down |
| `seeds` | The base seed, the stride, and the explicit per-member seed list |
| `actions` | Ordered log of the steps performed, each with status and wall-clock duration |
| `measurements` | The realized instantiation transforms (how far the retrieved analogs were actually stretched and rescaled) |
| `outputs` | Every artifact produced, with size and SHA-256 |

Declare the dataset identity in your config so it lands in the record:

```yaml
input:
  path: /data/precip.nc
  variable: precipitation
  dataset:                      # optional, free-form; copied verbatim into the record
    product: GPM IMERG Final Run
    version: V07 (GPM_3IMERGHH)
    doi: 10.5067/GPM/IMERG/3B-HH/07
    provider: NASA GES DISC
    bbox_w_s_e_n: [45.0, 23.5, 48.0, 26.5]
    period: 2001-01-01 to 2024-12-31
    note: hourly accumulations aggregated from half-hourly rates
```

**Re-checking a run later.** `--verify` re-hashes the recorded inputs and outputs and
compares the current code and library versions against the ones the run used:

```bash
python scripts/run_pipeline.py --verify output/run_001/provenance.json
```

Each row reports `MATCH`, `DIFFERS`, `MISSING`, `SKIPPED` or `WARN`; the exit code is `0`
when everything matches and `1` otherwise, so it can gate a CI job. A dirty working tree at
record time raises a `WARN`, because the commit alone then does not pin the code that ran.

---

## 5. Common errors & fixes

| Error message (excerpt) | Cause | Fix |
|---|---|---|
| `Input file not found` | Wrong path or missing file | Make sure `input.path` is an **absolute** path and the file exists |
| `KeyError: <variable_name>` | `input.variable` is wrong | Inspect the file with `xr.open_dataset(...)` to find the right name |
| `ValidationError: dims must be ...` | Dimension mapping doesn't match the file | Set `input.dims` to the actual dimension names in the file |
| `Observed slice is empty for ...` | `evaluation.obs_window` is outside the dataset's time range | Adjust `obs_window` to fall within the dataset (see `time_start` / `time_end` in `profile.json`) |
| `ValidationError: fewer than N events` | Dataset is too short or thresholds too strict — not enough events extracted | Lower `events.threshold`, `events.min_duration_hours`, or `events.min_total_volume` |
| `model_train_error: ...` | Too many event types vs. too few events — model can't be fit | In `states.rule_based`, use fewer bin edges (fewer types), or switch to `kmeans` with a small `n_clusters` |
| `MemoryError` / OOM | Dataset too large for available RAM | Try a smaller spatial subset or a shorter time window |

**Whatever the error is**, the full traceback is saved in `pipeline.log`.

---

## 6. Running multiple datasets

Create a separate config file per dataset and run them independently:

```bash
python scripts/run_pipeline.py -c configs/era5.yaml
python scripts/run_pipeline.py -c configs/cmorph.yaml
python scripts/run_pipeline.py -c configs/gpm.yaml
```

Or loop over them in bash:

```bash
for cfg in configs/*.yaml; do
    echo "=== Running $cfg ==="
    python scripts/run_pipeline.py -c "$cfg" || echo "FAILED: $cfg"
done
```

> Even if one config fails, the loop continues with the rest. The failed directory still contains `pipeline.log` and `pipeline_summary.json` (with `status: "failed"`) for diagnosis.

---

## 7. Second round: tuning parameters

Once the first run works end-to-end, you may want to explore how generation quality changes when key parameters are varied. The most useful knobs (see `scripts/pipeline_config.example.yaml` for full comments on every field):

| Effect you want to observe | Field(s) to change |
|---|---|
| Finer / coarser event segmentation | `events.threshold` ↑↓, `events.min_duration_hours`, `events.min_total_volume` |
| More / fewer event types | Add / remove edges in `states.rule_based.intensity_bins` / `duration_bins`; or switch to `states.method: kmeans` |
| Transition probabilities that vary by month | `model.condition_on: month` |
| Stricter / looser retrieval | `generation.retrieval.match_event_type`, `month_window`, `top_k` |
| Deterministic / stochastic selection | `generation.retrieval.selection_strategy: nearest` vs. `weighted_random` |
| Different sample from the same config | Change `generation.seed` |

For each tuning experiment, use a **fresh** `output.dir` so you can compare results side-by-side later.

---

## 8. Exit codes (for automated runs)

| Exit code | Meaning |
|---|---|
| `0` | Pipeline completed successfully |
| `1` | Pipeline started but failed at some step (see `pipeline.log` for details) |
| `2` | Bad invocation: command-line args or config parsing failed (error printed to stderr) |

---

## 10. Paper-grade configuration: conditioning, ensembles, and areal extremes

Here is what each switch does and when to use it.

### 10.1 Seasonal + diurnal conditioning and attribute coupling (`model:`)

```yaml
model:
  condition_on: season        # null | month | season  (season recommended)
  couple_event_attrs: true    # joint-resample (start_hour, duration, intensity)
  condition_start_hour: true  # snap onsets to the per-type diurnal preference
  daily_regime: false         # multi-day active/quiescent clustering (opt-in)
```

`condition_on: season` reproduces the seasonal cycle with far more events per period than `month`; `couple_event_attrs` and `condition_start_hour` sharpen the diurnal cycle and the event-scale joint structure. The v1.0 configuration of the paper conditions on the calendar month (`month`), with both switches on. `daily_regime` is optional — turn it on only if your climate has strong multi-day storm clustering.

### 10.2 Ensemble generation and evaluation (`generation.members`)

```yaml
generation:
  members: 24     # 1 = single realization; N>1 = N-member ensemble
```

- `members: 1` keeps the original behaviour: one synthetic cube, compared against `evaluation.obs_window` (14 charts).
- `members: N>1` generates N synthetic years and evaluates the **ensemble against the full observed climatology** (dispersion bands for the seasonal cycle, intensity, spatial structure, and extremes). `obs_window` is ignored in this mode. Use **>=24** for a paper-grade ensemble. Output goes to `evaluation/ensemble_metrics.json` + `report.md` + `figures/`.

### 10.3 Areal-extreme extrapolation (`areal_evt`)

```yaml
areal_evt:
  enabled: true
  duration_hours: 24
  threshold_q: 0.95
  return_periods: [2, 10, 50, 100, 500, 1000]
  design_return_periods: [100, 1000]
  min_years: 8
  n_templates: 20           # design fields per return period
  max_scale: 2.0            # a template must reach RL(T) with a factor <= this
  selection: farthest       # farthest | random: order of the eligible storms
  transpose: true           # shift the templates (generation.transposition rules)
  augment: true             # give them a symmetry and a deformation (generation.augmentation rules)
  write_fields: true        # also write the hourly field of every template
  seed: 0
```

This fits a peaks-over-threshold (generalized-Pareto) tail to the observed per-event peak D-hour **areal** (domain-mean) accumulation and reports return levels that extrapolate beyond the record, each with a block-bootstrap 5-95% confidence interval and a threshold-stability sweep (all in `areal_evt.json`). It then synthesizes a **set** of T-year areal storm fields: `n_templates` templates taken from the declustered pool of large observed storms (those above the same POT threshold, one per cluster, and only those that reach the return level with a coherent factor of at most `max_scale` and without any cell exceeding the largest value ever observed in the domain). With `selection: farthest` the set is built by construction: the largest eligible storm first, then at each step the eligible storm whose peak 24-h depth map is least correlated with those already chosen, so the set is as dissimilar as the pool allows; when more templates are asked for than storms are eligible, the order repeats and the repeats differ by their variants. Each template is given a symmetry and a deformation (`augment: true`, Sect. 10.4), shifted (`transpose: true`) and coherently rescaled so that its peak 24-h areal accumulation equals RL(T). Earlier versions always rescaled the single largest observed storm, so every design storm had the same footprint; the summary in `areal_evt.json` now says how many observed storms the set uses (`n_distinct_sources`, `n_eff_sources`, `n_eligible`), how many templates are repeats of a source (`n_repeats`), the largest pattern correlation among the distinct templates (`pattern_corr_max`), the symmetry counts and the median deformation (`augmentation`), and whether it had to fall back to the three largest storms (`fallback_largest`).

Outputs per design return period: `areal_evt_templates_<T>yr.npz` (24-h depth maps over the peak window, with the grid), `areal_evt_templates_<T>yr.csv` (one row per template: source event and start time, `symmetry`, `n_admissible_symmetries`, `warp_amplitude_cells`, shift in cells, km and degrees, `shift_reach_km`, `shift_retained`, `scale_factor`, `peak_cell_intensity`, `peak_cell_vs_obs`, centroid) and `areal_evt_fields_<T>yr/template_NN.nc` (the hourly fields, `write_fields: true`).

Notes:
- Needs a **multi-year** record; it refuses to run on fewer than `min_years` (default 8) and logs why. The return-level uncertainty is honestly reported — expect **wide** intervals in arid climates with few extreme events.
- It does **not** change the generated cubes; it is an add-on analysis of the observed tail plus a synthesized design set.
- Keep `duration_hours: 24`: the tail pool and the template rescaling use the catalog's 24-h magnitude.

### 10.4 Upper-tail rule, transposition and geometric variants (`generation.tail_rule`, `generation.transposition`, `generation.augmentation`)

```yaml
generation:
  tail_rule:
    enabled: true           # default false = published behaviour (nearest analog for every token)
    threshold_q: 0.95
    k: 10
    max_distance: 2.0
    draw: cycle             # cycle (least-used first within a run) | independent
  transposition:
    mode: tail              # off | tail | all
    placement: uniform      # uniform | kernel
    climatology: multiplier # multiplier | tolerance | off
    multiplier_bound: null  # clip C(new)/C(old) to [1/b, b]; null = unbounded
    min_retained_volume: 0.85   # the one number: >= 85% of the storm stays, <= 15% of the field is filled
    fill: reflect           # reflect | zero | edge
    radius_mode: domain     # domain | footprint | fixed (the last two are the earlier rules; see the example config)
  augmentation:
    mode: tail              # off | tail | all (default tail when the tail rule is on)
    symmetry: auto          # auto (density ratio) | cover | off | all
    warp: uniform           # uniform | max | fixed | off
    warp_scale_cells: null  # default: pool median half-maximum footprint radius
    warp_amplitude_cells: null   # fixed mode only
    jacobian_bound: 2.0     # local area change at most x2
```

**What changed in this version (2026-10), for users of an earlier config.** The transposition no longer has a radius: `radius_mode`, `radius_factor_*`, `radius_min_km`, `radius_max_km`, `radius_km_*`, `kernel_sigma_fraction`, `anchor` and `climatology_tolerance_factor` are still accepted but only matter under the earlier rules (`radius_mode: footprint|fixed`, `placement: kernel`, `climatology: tolerance`). New keys: `tail_rule.draw`, `transposition.placement`, `transposition.climatology`, `transposition.multiplier_bound`, the whole `augmentation` block, and `areal_evt.selection` / `areal_evt.augment`. New defaults when the tail rule is on: least-used draw, uniform placement over the whole domain, climatology multiplier, variants on. A config that only sets `tail_rule.enabled: true` and `transposition.mode: tail` therefore now runs the new rules. With the tail rule off nothing changed: the generated cubes are bit-identical to the earlier version. Outputs gained the columns and keys listed in Sect. 3 and 10.3.

| Key | Default | What it does |
|---|---|---|
| `tail_rule.enabled` | false | large tokens (peak 24-h areal accumulation above the `threshold_q` quantile) take an analog from the declustered tail pool instead of their own source |
| `tail_rule.k`, `max_distance` | 10, 2.0 | candidate neighbourhood: the k structurally nearest pool storms within that distance |
| `tail_rule.draw` | cycle | least-used first within a run (a candidate is drawn only if none of the token's candidates has been used fewer times); `independent` = every token draws on its own |
| `tail_rule.alpha_bounds` | [0.5, 2] | bound of the coherent factor that brings the analog to the token's magnitude |
| `transposition.mode` | off | `tail`: shift large tokens; `all`: shift every token (ordinary tokens without variants) |
| `transposition.placement` | uniform | uniform among the admissible shifts; `kernel` = the earlier Gaussian kernel (needs a radius) |
| `transposition.min_retained_volume` | 0.85 | admissibility, both sides: at least this share of the storm stays inside, at most 1 minus it of the final field comes from the fill |
| `transposition.climatology` | multiplier | multiply the moved field by C(new)/C(old); `tolerance` = the earlier hard constraint; `off` |
| `transposition.multiplier_bound` | null | clip the multiplier; consider 2 on domains whose climatology spans more than a factor 3 |
| `transposition.fill` | reflect | what fills the vacated strip: the storm's mirror image, nothing (`zero`) or the boundary values (`edge`) |
| `augmentation.mode` | tail (when the tail rule is on) | which tokens get a symmetry and a deformation |
| `augmentation.symmetry` | auto | propose one of the four grid symmetries uniformly, accept with the pool's density ratio for the storm's new direction and orientation; `cover` = the earlier coverage rule; `all`; `off` |
| `augmentation.warp` | uniform | deformation amplitude uniform between 0 and the largest the area bound admits; `max`, `fixed` (`warp_amplitude_cells`), `off` |
| `augmentation.jacobian_bound` | 2.0 | local area change at most this factor (also excludes folding) |
| `augmentation.warp_scale_cells` | null | deformation scale; default the pool's median half-maximum footprint radius |
| `areal_evt.selection` | farthest | order of the design templates: farthest-point by pattern dissimilarity, or `random` |
| `areal_evt.augment` | true | templates get the `augmentation` variants |

The same options exist as flags of `scripts/ensemble_eval.py` for script users (`--tail-rule`, `--tail-draw`, `--transpose`, `--shift-placement`, `--shift-climatology`, `--shift-multiplier-bound`, `--shift-min-retained`, `--shift-fill`, `--shift-radius-mode`, `--augment`, `--augment-symmetry`, `--augment-warp`, `--augment-warp-scale`, `--augment-warp-amplitude`, `--augment-jacobian-bound`; `python scripts/ensemble_eval.py --help`) and of `scripts/exp_areal_evt.py` for the design sets of the paper regions.

With the default (`nearest` or `weighted_random`) rule a token carries the co-sampled attributes of one real storm, so its nearest analog is that storm and the field is reused verbatim. For ordinary storms that is the intended, highest-fidelity behaviour. For the largest storms it means every synthetic extreme is one of a handful of observed fields, in a sparse library often the same one. The **tail rule** changes only how tokens above the POT threshold (the `threshold_q` quantile of the per-event peak 24-h areal accumulation, the same threshold as `areal_evt`) are instantiated: the analog is drawn from the declustered pool of large storms by structural similarity (log duration, mean and maximum wet area, soft month, type and magnitude terms), the token's own source storm is excluded, the pick is Gaussian-weighted among the `k` nearest within `max_distance`, and the field is rescaled so that its peak 24-h areal accumulation equals the token's (factor within `alpha_bounds`). The macro layer (when events occur, their attributes) is unchanged. A tail analog is resampled to the token's duration day by day (`duration_mode: token_daily`): days are mapped nearest-neighbour with the peak day forced in, and the hour of day is kept with the analog's onset hour put back on the clock, so the diurnal cycle inside a multi-day storm survives a change of duration (hourly resampling of a 300-hour storm by a factor 0.7 would turn its 24-hour cycle into a 17-hour one). Candidates more than a factor `max_duration_ratio` (2) away in duration are excluded; a soft magnitude term (`magnitude_weight` 0.5) keeps the analog's magnitude near the token's; the coherent factor is bounded to `alpha_bounds` ([1/2, 2]).

With `draw: cycle` (the default) the large tokens of one member (one run) share the pool without piling up on the same few storms: a candidate is drawn only if no other candidate of the token's neighbourhood (its `k` nearest) has been used fewer times for the member so far (least-used first); the Gaussian weights are kept among those. For a fixed neighbourhood this cycles through it. No parameter, never runs dry, the first large token of a member draws as under `draw: independent`.

**Transposition** shifts a retrieved field as a whole by an integer number of cells, the same shift at every hour. The default rule has one number. Every shift is a candidate (`radius_mode: domain`); one is drawn uniformly among the admissible ones (`placement: uniform`); a shift is admissible when at least `min_retained_volume` (0.85) of the storm's accumulation stays inside the domain, so at most 15% of the field is the strip filled with the field mirrored across the new edge (`fill: reflect`; `fill: zero` leaves it dry, which gave a wet-fraction bias of 2 to 3 points and a spurious edge in the spatial statistics). The per-cell climatology C(y,x) of the record (mean hourly rate, smoothed) is a multiplier, not a constraint (`climatology: multiplier`): the shifted field is multiplied by C(dest)/C(origin) cell by cell, so a storm takes on the pattern of where it lands; the coherent factor that follows restores the magnitude. `mode: tail` shifts tail tokens only; `mode: all` also shifts ordinary tokens. The earlier rules remain for comparison: a radius in km scaled with the storm's half-maximum footprint (`radius_mode: footprint`, factors `radius_factor_tail` / `radius_factor_all`, bounds `radius_min_km` / `radius_max_km`) or fixed (`radius_km_tail` / `radius_km_all`), a zero-centred Gaussian kernel of width R/2 that prefers small shifts (`placement: kernel`), and the hard constraint that the storm's anchor may change ln C by at most ln(`climatology_tolerance_factor`) (`climatology: tolerance`; on the three paper domains it never rejected a shift the retained-volume floor admitted).

Every run measures the outcome in `transform_stats.json` and the provenance record: the number of distinct and the effective number of observed storms behind the tail tokens, the self-match rate, and the shift statistics (fraction moved, median shift and reach, minimum retained volume, range of the multiplier).

**Geometric variants** (`generation.augmentation`) give a reused storm a different shape without touching anything local about it (texture, connectivity, hourly evolution, diurnal cycle). First a grid symmetry: one of identity, mirror across either axis and 180-degree rotation is proposed uniformly and accepted with probability min(1, r), where r is the ratio of the pool's density of motion directions and of pattern orientations at the storm's transformed values to that at its original values (`symmetry: auto`; each pool storm contributes a von Mises kernel of its own uncertainty, so slow storms and round storms constrain nothing). The variants therefore keep the pool's distribution of directions and orientations: no storm is sent against a prevailing flow, a mirror across a storm's own motion axis is accepted as often as proposed, and in a domain without a preferred direction every symmetry passes. `symmetry: cover` is the earlier rule (admissible when any one pool storm covers the transformed values; it flattened the direction distribution where the pool had a preferred direction), `all` admits every symmetry, `off` none. Then a smooth random deformation at the pool's core scale (median half-maximum footprint radius): its amplitude is drawn uniformly between zero and the largest value under which the local area changes by at most `jacobian_bound` (2, the same factor as the intensity bound), applied by nearest-neighbour resampling so the variant holds only values of the source field. `warp: max` always takes the largest, `warp: fixed` the rms `warp_amplitude_cells`; `warp_scale_cells` overrides the scale. Both operations precede the shift; the magnitude is restored by the factor. `transform_stats.json` reports the symmetry counts, the acceptance of the proposals and the deformation statistics; every token's record carries its symmetry, the proposal and its ratio, the amplitude, the largest admissible amplitude and the Jacobian range.

The design-storm set of `areal_evt` is chosen by construction (`selection: farthest`): the largest eligible storm first, then repeatedly the eligible storm least correlated (pattern correlation of the peak 24-h depth map) with those already chosen; when more templates are requested than storms are eligible the order repeats and the summary reports `n_repeats` and the largest pattern correlation among the distinct templates. `selection: random` draws without replacement while the pool lasts.

---

## Example on the quick-start record

`examples/quickstart/pipeline_saudi.yaml` runs the pipeline on the 24-year Saudi Arabia record of the paper (three synthetic years of 2020, evaluated against the full record):

```bash
python scripts/run_pipeline.py -c examples/quickstart/pipeline_saudi.yaml
```

`scripts/smoke_large_storms.yaml` runs it with the upper-tail rule, the transposition, the geometric variants and the design sets switched on; it expects the data record unpacked in the repository root (`data/processed/saudi_hourly.nc`).
