# Reproducing the results of the paper

This guide explains how every figure, table and number of the RainForge v1.0 paper is
produced, and how to rerun each step. It assumes the installation of the
[user guide](user_guide.md) (Sect. 3) and the data record
(https://doi.org/10.5281/zenodo.25793211) unpacked in the repository root:

```bash
for z in /path/to/rainforge_v1.0_*.zip; do unzip -q -n "$z"; done
sha256sum -c data_record/SHA256SUMS
```

For bit-for-bit results use the environment of `environment-lock.yml`.

## Overview

```text
IMERG V07 half-hourly ──(crop / download + aggregate)──▶ data/processed/<region>_hourly.nc        [archived]
        │  scripts/bootstrap_project.py                                         (level 4, minutes)
        ▼
projects/<project>/  event catalog, event store, typed catalog                 [3 archived, 36 rebuilt]
        │  scripts/ensemble_eval.py, scripts/baselines.py                      (level 3, ~130 core-hours)
        │  driven by audit/revision/scripts/run_*.sh and x7_matrix.py / x7_run.py
        ▼
audit/revision/runs*/<run>/  ensemble_metrics.json, run_provenance.json, members/   [archived]
        │  audit/revision/scripts/x7_*.py, analyze_*.py, r7_*.py, x6_*.py      (level 2, hours)
        ▼
audit/revision/results_x7/, results_r7/, x6/                                   [archived]
        │  scripts/fig_paper_v6.py, paper/v6/audit/generate_tables.py          (level 1, minutes)
        ▼
paper/v6/figures/, paper/v6/tables/, paper/v6/source_data/                     [figures in the paper; source data archived]
```

`audit/revision/v6_plan/v6_run_registry.json` names the run directory behind every
model setting of the paper, and `paper/v6/audit/numbers_ledger.csv` traces every
number quoted in the paper to a file and field, with its definition, sample, model
setting and interval type. (`audit/` and `v6` are the names of the evaluation and of
the manuscript revision in the development repository; they are kept so that every
path in the records resolves.)

## Level 1: figures and tables from the archived results

```bash
python scripts/fig_paper_v6.py                    # all figures -> paper/v6/figures/
python scripts/fig_paper_v6.py --only fig_regions_cv
python paper/v6/audit/generate_tables.py          # tables -> paper/v6/tables/, data -> paper/v6/source_data/
```

Both scripts read only archived files (registered runs, results, the hourly records and
the project catalogs) and write a manifest of the inputs
they read with their SHA-256 (`paper/v6/audit/figure_sources.json`,
`table_sources.json`); compare it with the archived manifest to confirm that the same
inputs were used (copy the archived manifests aside first, then run
`tools/compare_manifests.py`). The regenerated `source_data/*.csv` should be identical to the
archived ones; PDF and PNG bytes can differ between Matplotlib versions. The map of
the study regions needs Cartopy and downloads the Natural Earth coastlines on first use.

### Figures and tables

Generated from `paper/v6/audit/figure_sources.json` and `table_sources.json` (`<region>` stands for `amazon`, `saudi` and `europe`, `<project>` for the project of the region, `amazon_gap12`, `saudi_v3` and `europe_v3`; run directories are under `audit/revision/`).

| Figure file (`--only` key) | Function in `scripts/fig_paper_v6.py` | Inputs read |
|---|---|---|
| `fig_pipeline_flow` | `pipeline` | `data/processed/<region>_hourly.nc`, `packages/core/rainforge_core/models/config.py`, `packages/core/rainforge_core/models/fit.py`, `projects/<project>/project.json`, `projects/<project>/states`, `runs/<region>_R3` |
| `fig_study_area` | `study` | `data/processed/<region>_hourly.nc` |
| `fig_regions_baselines` | `compare` | `projects/<project>/evaluation/baseline_markov_n100`, `projects/<project>/evaluation/baseline_nsrp_n100`, `runs/<region>_R3`, `runs_x7/<region>_naive` |
| `fig_regions_ablation` | `ablate` | `results_x7/dependence.csv`, `runs/<region>_R3`, `runs/<region>_R4`, `runs_x7/<region>_abl_nocouple`, `runs_x7/<region>_abl_nomonth`, `runs_x7/<region>_abl_nosnap`, `runs_x7/<region>_naive` |
| `fig_regions_cv` | `cross_validation` | `results_x7/cv_bands.csv`, `results_x7/source_data/cross_validation.csv`, `runs_x7/<region>_cv1_full`, `runs_x7/<region>_cv2_full`, `runs_x7/<region>_cv3_full`, `runs_x7/<region>_cv4_full` |
| `fig_regions_idf` | `idf` | `results_x7/idf_cells.csv` |
| `fig_areal_evt` | `areal` | `projects/<project>/designstorm`, `projects/exp_areal_evt.json`, `runs/<region>_R3` |
| `fig_regions_novelty` | `similarity` | `results_x7/novelty.csv` |
| `fig_regions_extremes` | `cycles` | `results_x7/equal_length_insample.csv`, `results_x7/intensity_quantiles_eq.csv`, `runs/<region>_R3` |
| `fig_timing` | `timing` | `projects/<project>/states`, `results_r7/r7_metrics.csv`, `results_r7/r7_phase_restored_curves.csv`, `runs/<region>_R3`, `runs_r7/<region>_R7` |
| `fig_design_before_after` | `templates` | `data/processed/<region>_hourly.nc`, `projects/<project>/designstorm`, `projects/<project>/states`, `projects/exp_areal_evt.json` |
| `fig_regions_tail` | `mappings` | `results_x7/tail_native.csv`, `results_x7/tail_native_idf_by_duration.csv`, `runs/<region>_R3`, `runs_x7/<region>_tailmode_native`, `runs_x7/<region>_tailmode_tail`, `runs_x7/<region>_x8_hourly` |
| `fig_spatial` | `spatial` | `results_x7/arf.csv`, `results_x7/corr.csv` |

`paper/v6/audit/generate_tables.py` writes 11 tables (`tables/ablation.tex`, `tables/cv.tex`, `tables/dependence.tex`, `tables/design_distributions.tex`, `tables/design_templates.tex`, `tables/diurnal.tex`, `tables/domain.tex`, `tables/sensitivity.tex`, `tables/tail.tex`, `tables/thresholds.tex`, `tables/timing.tex`) and 49 source-data files under `paper/v6/`, from `projects/cv_phi_check.json`, `projects/exp_areal_evt.json`, `results_r7/idf_summary.csv`, `results_r7/r7_metrics.csv`, `results_r7/r7_offset_weights.csv`, `results_r7/r7_phase_restored_curves.csv`, `results_r7/r7_phase_restored_summary.csv`, `results_r7/r7_source_usage.csv`, `results_x7/arf.csv`, `results_x7/corr.csv`, `results_x7/cv_bands.csv`, `results_x7/cv_bands_summary.csv`, `results_x7/d1_summary.csv`, `results_x7/d1_three_terms.csv`, `results_x7/dependence.csv`, `results_x7/dependence_diff.csv`, `results_x7/dependence_folds_<region>.csv`, `results_x7/design_depth_R3.csv`, `results_x7/design_depth_R3_gevml_diag.json`, `results_x7/equal_length_insample.csv`, `results_x7/equal_length_insample_summary.csv`, `results_x7/idf_cells.csv`, `results_x7/idf_summary.csv`, `results_x7/intensity_quantiles_eq.csv`, `results_x7/intensity_quantiles_eq_checks.json`, `results_x7/novelty.csv`, `results_x7/source_data/ablation.csv`, `results_x7/source_data/baselines.csv`, `results_x7/source_data/cross_validation.csv`, `results_x7/source_data/cross_validation_naive.csv`, `results_x7/source_data/cross_validation_notrans.csv`, `results_x7/source_data/domain_extent.csv`, `results_x7/source_data/parameter_sensitivity.csv`, `results_x7/source_data/tail_modes.csv`, `results_x7/source_data/tail_sensitivity.csv`, `results_x7/source_data/x8.csv`, `results_x7/tail_native.csv`, `results_x7/tail_native_idf_by_duration.csv`, `results_x7/tail_native_idf_cells.csv`, `runs/<region>_R3`, `runs/<region>_R4`, `runs_x7/<region>_abl_nocouple`, `runs_x7/<region>_abl_nomonth`, `runs_x7/<region>_abl_nosnap`, `runs_x7/<region>_naive`, `runs_x7/<region>_tailmode_native`, `runs_x7/<region>_tailmode_tail`, `runs_x7/<region>_x8_hourly`, `x6/sens_annual_maxima_changes.csv`, `x6/sens_climate.csv`, `x6/sens_design_templates.csv`, `x6/sens_flagged_cellhours.csv`, `x6/sens_idf_cells_R3.csv`, `x6/sens_idf_summary_R3.csv`.


## Level 2: post-processed results from the archived member records

Each script reads run records (`ensemble_metrics.json`, `members/`) and the observed
record, and writes into `audit/revision/results_x7/`, `results_r7/` or `x6/`. Besides the
registered runs, the record holds the intermediate sequencing runs R0–R2 (`runs/`) and
R0, R5, R6 (`runs_x1/`) and the areal-reduction-factor outputs (`runs_x7/expA/`), which
some of these scripts read. The scripts overwrite their outputs, so keep an untouched
copy of the data record and compare with `tools/compare_outputs.py`
(identical bytes, equal content, or numbers within a relative 10⁻⁹). Run
`bash rebuild_projects.sh` first (level 4): `x7_idf.py` reads the 6° and 9° projects.
Most scripts take seconds to minutes; the grid-cell IDF comparisons are the slow ones
(`x7_idf.py` about 4.5 h with its four processes, `idf_runs.py` about 30 min per run,
`x6_sensitivity.py` and `x6_sensitivity_R3.py` about 15 min each). One regenerated file
differs from the archived one in a label only: `projects/exp_areal_evt.json` records the
default duration mapping of the upper-tail pool (`tail_pool.duration_mode`), which is now
`native` and was `token_daily` when the file was written; the design-storm path never
uses the mapping, and every number in the file is identical.

| Result | Script (`audit/revision/scripts/`) |
|---|---|
| `results_x7/source_data/*.csv`: summary tables (benchmarks, ablation, cross-validation, domain size, parameter sensitivity, upper-tail modes and sensitivity) | `x7_tables.py` |
| `results_x7/idf_summary.csv`, `idf_cells.csv`: grid-cell IDF comparison | `x7_idf.py` (procedure in `idf_core.py`) |
| `results_x7/idf_ratio48.csv`: 48-h / 24-h annual-maximum ratios | `x7_idf_ratio.py` |
| `results_x7/d1_*.csv`: decomposition of the diurnal-occurrence error | `x7_d1.py` |
| `results_x7/dependence*.csv`: adjacent-event dependence, in sample and by fold | `x7_dependence.py` |
| `results_x7/arf.csv`, `corr.csv`: areal reduction factors and correlation distance | `x7_arf.py` |
| `results_x7/cv_bands*.csv`: cross-validation coverage of six-year intervals | `x7_cv_bands.py` |
| `results_x7/equal_length_insample*.csv`: in-sample coverage of multi-year intervals | `x7_equal_length.py` |
| `results_x7/intensity_quantiles_eq*`: wet-hour intensity quantiles over 24-year intervals | `x7_quantiles_eq.py` (with `field_capture.py --mode quantiles`) |
| `results_x7/novelty.csv`: wet-window similarity to the observed record | `x7_novelty.py` |
| `results_x7/tail_native*.csv`: upper-tail duration mappings | `x7_tail_native.py` |
| `results_x7/design_depth_R3*`: annual design-depth fits | `x7_design_depth.py` |
| `results_r7/*`: phase-conditioned timing (R7) against the default model | `analyze_R7.py`, `r7_phase_restored.py`, `r7_source_usage.py`, `r7_offset_diurnal.py`; IDF of R7: `IDF_RUNBASE=audit/revision/runs_r7 IDF_OUT=audit/revision/results_r7 python audit/revision/scripts/idf_runs.py R7`, then `idf_unified.py` |
| `results_x1/idf_*.csv`: grid-cell IDF of R0, R3, R5 and R6, read by `idf_unified.py` and checked by `x7_idf.py` | `idf_runs.py` |
| `x6/*`: quality-control sensitivity of six suspicious Saudi cell-hours | `x6_sensitivity.py`, `x6_sensitivity_R3.py`; the raw-granule tables (`x6_cellhours.csv`, `x6_cropped.nc`, …) need `x6_fetch.py` and `x6_analyze.py` (see `x6/raw_SOURCE.md`) |
| `projects/exp_areal_evt.json`, `projects/*/designstorm/areal_evt_templates_*.npz`: areal extremes and conditional design storms | `scripts/exp_areal_evt.py` |
| `projects/*/designstorm/design_gev_sensitivity.json`: Gumbel and GEV fits of the design depth | `scripts/diag_design_gev.py` (from the v5 `design_pointwise.json`) |
| `projects/cv_phi_check.json`: wet-cell-fraction rule from training years only | `scripts/cv_blocked.py phi-check` |
| `paper/v6/audit/numbers_ledger.csv` | `v6_ledger.py`; it also compares every value with the previous, unpublished manuscript version, whose files are not in the record, so it does not run from the record alone; the archived ledger keeps the final values and their sources |

`x7_quantiles_eq.py` needs every wet-hour intensity of the 100 default members, which
the run records do not keep; `field_capture.py` regenerates the members (checking each
against the archived run) and stores them, a few minutes per region:

```bash
for rp in amazon:amazon_gap12 saudi:saudi_v3 europe:europe_v3; do
  r=${rp%%:*}; p=${rp#*:}
  python audit/revision/scripts/field_capture.py --root . --mode quantiles \
      --out output/quantiles/R3_$r.npz --check-run audit/revision/runs/${r}_R3 \
      --keep-values output/quantiles/values_$r -- --project projects/$p --members 100
done
python audit/revision/scripts/x7_quantiles_eq.py output/quantiles
```

## Level 3: regenerating the ensembles

Every run directory holds `run_provenance.json`, whose `command` field is the exact
command that produced it; only the repository root, recorded as `/path/to/RainForge`,
has to be replaced by your checkout (`tools/replay_check.py` does this). The runs
were launched by these drivers, each documented in its header:

| Runs | Driver |
|---|---|
| `audit/revision/runs/<region>_R3`, `_R4`: default model and no type transitions, 100 members | `audit/revision/scripts/run_R0_R4.sh` |
| `audit/revision/runs_x1/<region>_R3`: the same members with annual maxima and cell dry spells | `audit/revision/scripts/run_R5_R6.sh` |
| `audit/revision/runs_r7/<region>_R7`: phase-conditioned timing | `audit/revision/scripts/run_R7.sh` |
| `audit/revision/runs_x7/*`: naive resampling, ablations, parameter sensitivity, 6° and 9° domains, four-fold cross-validation, upper-tail settings, areal reduction factors (105 ensembles, 9 ARF jobs) | `python audit/revision/scripts/x7_matrix.py` writes the job list; `python audit/revision/scripts/x7_run.py` runs it |
| `projects/<project>/evaluation/baseline_{markov,nsrp}_n100`: Markov-chain and NSRP benchmarks | `scripts/baselines.py` (commands in the run records) |

Notes:

- The default duration mapping of the upper-tail rule changed from `token_daily` to
  `native` after the evaluation runs. The recorded commands of upper-tail runs do not
  name the mapping; pass the value recorded in `run_provenance.json`
  (`arguments.tail_duration`) with `--tail-duration`. `x7_matrix.py` already does.
- The ensemble runs need the projects. The three paper projects are archived; the 36
  others are rebuilt with `bash rebuild_projects.sh` (level 4).
- `x7_run.py` refuses to start when tracked code differs from the commit it records, so
  it needs a git checkout with a clean working tree (a clone of the repository, or
  `git init && git add -A && git commit` in an unpacked archive). A job whose directory
  holds a `status.json` marked done counts as finished, so run it in a checkout without
  the archived `runs_x7/`.
- The drivers pin every process to one core with `taskset`, numbered for the authors'
  machine (cores 0–23; `post_R7.sh` uses 36–38). On another machine change the core
  numbers or drop `taskset`; pinning does not change the results.
- Each run is single-threaded. Run times and peak memory per run class are in
  `audit/revision/scripts/x7_matrix.py` (`T100`, `PEAK_GB`) and in every run's
  `time.txt`; the whole set took about 130 single-core hours, and the 9° domains need
  up to about 70 GB of memory.
- Members are generated with seeds 0–99 and member *m* does not depend on the
  ensemble size, so a few members suffice to check a run:

  ```bash
  python scripts/ensemble_eval.py --project projects/saudi_v3 --members 3 --year 2020 \
      --save-members --skip-metrics --no-figures --out-dir output/check_R3
  ```

  The first three members equal those of `audit/revision/runs/saudi_R3/members`
  (compare `hourly.npz` and `tokens.parquet`; `examples/quickstart/check_quickstart.py`
  does this for Saudi Arabia). For any run, `tools/replay_check.py` executes the
  recorded command again with a few members and compares them bit for bit:

  ```bash
  python tools/replay_check.py --out output/replay --members 2 \
      audit/revision/runs/saudi_R3 audit/revision/runs_x7/europe_tailmode_tail
  ```

## Level 4: rebuilding the projects from the hourly records

```bash
bash rebuild_projects.sh            # every project used by a registered run
python check_project_rebuild.py     # compares each typed event catalog with the one the runs used
```

The settings of every project, and the runs that used it, are in
`audit/revision/v6_plan/project_builds.json`. For the three regions:

```bash
python scripts/bootstrap_project.py --raw data/processed/amazon_hourly.nc --threshold 0.1 --min-duration 1 --max-gap 12 --min-volume 0.0 --wet-fraction 0.1  --n-clusters 8 --project-id amazon_gap12
python scripts/bootstrap_project.py --raw data/processed/saudi_hourly.nc  --threshold 0.1 --min-duration 1 --max-gap 12 --min-volume 0.0 --wet-fraction 0.02 --n-clusters 8 --project-id saudi_v3
python scripts/bootstrap_project.py --raw data/processed/europe_hourly.nc --threshold 0.1 --min-duration 1 --max-gap 12 --min-volume 0.0 --wet-fraction 0.02 --n-clusters 8 --project-id europe_v3
```

## Level 5: the hourly records from IMERG

See the user guide, Sect. 7, and the data record's README. The archived cubes are the
ones the paper used; cubes rebuilt from GES DISC differ slightly in value.

## Verification of this release

The release was checked as follows before archiving (2026-12-28), with the
scripts in `tools/`, in a new environment built from `environment-lock.yml` and a
working copy made only of the two archived records.

Linux 6.8.0-90-generic, AMD Ryzen Threadripper PRO 5965WX 24-Cores; conda environment from `environment-lock.yml` (Python 3.11), `rainforge_core` 1.0.0 installed from the code record. The authors' development repository was hidden from the verification (an empty directory mounted over it), so that nothing outside the two records could be read.

| Check | What was run | Result |
|---|---|---|
| Unit tests | `pytest packages/core/tests` | 323 passed (65 s) |
| Command-line tools | `--help` of the entry-point scripts | 14 of 14 respond |
| Quick start | `examples/quickstart/run_quickstart.sh`: build the Saudi project, 5 members, compare members 0–2 with the published run | 3 of 3 checks identical; 2 min 39 s wall, 4.9 GB peak memory |
| Project build | `bootstrap_project.py` on the Saudi record | 42 s wall, 1.2 GB peak |
| Configuration pipeline | `run_pipeline.py -c examples/quickstart/pipeline_saudi.yaml` | completed (2 min 19 s) |
| Archives | unpack the five archives in the code repository (`unzip -n`); `sha256sum -c data_record/SHA256SUMS` | every file matches |
| Level 1: figures | `fig_paper_v6.py`: 13 figures | 13 of 13 read the same inputs (paths and SHA-256) as the archived manifest; 13 of 13 identical PDF, PNG and SVG bytes |
| Level 1: tables | `generate_tables.py` | same inputs: yes; 60 of 60 table and source-data files identical |
| Level 1: source data | `paper/v6/source_data/*` against the archive | 50 of 50 identical |
| Level 2 | 27 post-processing steps from the run records (slowest `x7_idf.py`, 4 h 27 min) | 77 of 78 regenerated result files reproduced (77 identical bytes); differing: `projects/exp_areal_evt.json` (only the recorded label `tail_pool.duration_mode`; every number identical) |
| Level 2: regenerated members | `field_capture.py`: the 100 default members of each region | domain-mean hourly series identical to the archived runs in 300 of 300 members |
| Level 3 | `tools/replay_check.py`, first two members of 11 runs on the archived projects | 11 of 11 bit-identical (hourly domain means, wet-cell counts, event tables) |
| Level 3 on rebuilt projects | `tools/replay_check.py`, first two members of 6 runs on rebuilt projects | 6 of 6 bit-identical (hourly domain means, wet-cell counts, event tables) |
| Level 4 | `rebuild_projects.sh`: 36 projects rebuilt from the hourly records (28 min 56 s); `check_project_rebuild.py --all` | typed event catalogs identical to those the runs used for 39 of 39 projects (36 rebuilt, 3 archived) |

Not checked: level 5 (the hourly records from GES DISC); the complete ensembles of the replayed runs other than the three default R3 runs regenerated in level 2 (only their first two members were replayed); `x6_analyze.py`, which needs the raw granules; `v6_ledger.py`, which needs the previous manuscript version.

