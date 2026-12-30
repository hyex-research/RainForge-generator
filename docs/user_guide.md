# RainForge v1.0 user guide

RainForge generates synthetic hourly precipitation fields on a regular grid from an
observed hourly record of the same grid. This guide covers installation, the two ways
to run the generator, preparing input data, and the outputs. The algorithms are
described in the paper and in [methodology.md](methodology.md); how each result of the
paper was produced is in [reproducing_the_paper.md](reproducing_the_paper.md).

Contents

1. [Concepts](#1-concepts)
2. [Requirements](#2-requirements)
3. [Installation](#3-installation)
4. [Quick start](#4-quick-start)
5. [Workflow A: project and ensemble (the v1.0 configuration)](#5-workflow-a-project-and-ensemble-the-v10-configuration)
6. [Workflow B: the YAML pipeline](#6-workflow-b-the-yaml-pipeline)
7. [Input data](#7-input-data)
8. [Provenance records](#8-provenance-records)
9. [Troubleshooting](#9-troubleshooting)

---

## 1. Concepts

| Term | Meaning |
|---|---|
| record | the observed hourly precipitation cube (time, y, x), in mm per hour |
| event | a domain-scale wet spell extracted from the record: consecutive wet hours, where an hour is wet if at least a given fraction of cells exceeds the wet threshold, with dry gaps up to a bridging length merged |
| event type | a cluster of events with similar duration, intensity and wet area (k-means on the event features) |
| event library / store | the hourly field of every observed event, kept so that synthetic events can reuse observed spatial structure |
| project | a directory holding the normalized record, the event catalog, the event store and the typed catalog of one region |
| token | one synthetic event drawn by the semi-Markov model: a type, an onset hour, a duration, an intensity, a wet area and the dry gap before it |
| member | one synthetic year (or period) generated with its own seed; an ensemble is a set of members |

The generator draws a sequence of tokens with a semi-Markov model whose transition
matrices, dry-gap distributions and joint (onset hour, duration, intensity, wet area)
distributions are conditioned on the calendar month. For each token it retrieves an
observed event of the same type and similar attributes and instantiates it: the
observed field is stretched to the token's duration and rescaled to its intensity.
Members are evaluated against the full observed record and its interannual spread.

## 2. Requirements

**Software.** Python 3.10 or later with numpy, pandas, xarray, netCDF4, zarr,
scikit-learn, scipy, matplotlib, pyarrow and PyYAML (`environment.yml`). The results
of the paper were produced on Linux x86-64 with Python 3.11.15 and the versions pinned
in `environment-lock.yml`. Cartopy is needed only for the map of the study regions.
No compiled code, GPU or MPI is used. Each run uses one CPU core; independent runs
can be launched in parallel.

**Hardware.** Measured on one core of a Linux workstation (AMD Ryzen Threadripper PRO
5965WX, 24 cores, 503 GB memory) for a 30 × 30 domain (3° × 3° at 0.1°) and 24 years of hourly data:

| Step | Time | Peak memory |
|---|---|---|
| build a project (`bootstrap_project.py`) | about 30 s | 1.2 GB |
| generate one synthetic year | about 3 s | |
| generate 100 members with the full per-member records (`--save-members`, which computes the annual maxima and dry spells of every cell) | 25–30 min | |
| generate and evaluate 5 members (the quick start) | about 2 min | 5 GB |
| generate and fully evaluate 100 members (`ensemble_eval.py`) | 2.7–3.7 h | about 8 GB |

Evaluation dominates the cost. Memory and time grow with the number of grid cells:
10-member runs needed about 21–24 GB on 6° × 6° domains and 46–53 GB on 9° × 9°
domains, and the largest 100-member run of the paper peaked at about 70 GB. All runs
of the paper together took about 130 single-core hours.

## 3. Installation

```bash
git clone https://github.com/hyex-research/RainForge-generator.git RainForge        # or unpack the Zenodo archive
cd RainForge
conda env create -f environment.yml              # recent versions, lower bounds only
#   or, to use the exact versions of the paper:
# conda env create -f environment-lock.yml       # creates the environment rainforge-v1.0
conda activate rainforge
pip install -e packages/core
```

Check the installation:

```bash
python -c "import rainforge_core; print(rainforge_core.__version__)"    # 1.0.0
pytest packages/core/tests -q
```

Without conda, `pip install -e "packages/core[dev]" matplotlib pyarrow pyyaml` in a
Python 3.11 virtual environment is enough for the generator and the tests.

All commands in this guide are run from the repository root.

## 4. Quick start

```bash
bash examples/quickstart/run_quickstart.sh
```

builds the Saudi Arabia project of the paper from the archived hourly IMERG cube,
generates and evaluates five synthetic years, and checks that the first three are
identical to the first three members of the paper's run. The steps are explained in
[examples/quickstart/README.md](../examples/quickstart/README.md).

## 5. Workflow A: project and ensemble (the v1.0 configuration)

This is the workflow of the paper. A project is built once per record; ensembles are
then generated and evaluated from it with `scripts/ensemble_eval.py`, whose defaults
are the RainForge v1.0 configuration.

### 5.1 Build a project

```bash
python scripts/bootstrap_project.py --raw data/processed/saudi_hourly.nc \
    --threshold 0.1 --min-duration 1 --max-gap 12 --wet-fraction 0.02 \
    --n-clusters 8 --project-id saudi
```

| Option | Meaning | Paper value |
|---|---|---|
| `--raw` | hourly record (NetCDF or Zarr), dims time/lat/lon by default (`--time`, `--y`, `--x`), variable `--var` (default `precipitation`), unit `--unit` (default `mm/h`) | |
| `--threshold` | wet threshold of a cell (mm/h) | 0.1 |
| `--wet-fraction` | fraction of wet cells that makes an hour wet | 0.02 (Saudi Arabia, Europe), 0.1 (Amazon) |
| `--max-gap` | dry gaps of up to this many hours are bridged within an event | 12 |
| `--min-duration`, `--min-volume` | minimum event duration (h) and volume | 1, 0 |
| `--n-clusters` | number of event types (k-means) | 8 |
| `--mask-years Y1-Y2` | set these years to missing before extraction (cross-validation) | |
| `--projects-root`, `--project-id` | where the project is written (default `projects/<random id>`) | |

The project directory contains `project.json` (the settings), `normalized/` (the
record as Zarr), `events/catalogs/` (one row per event with its features),
`events/stores/` (the hourly field of every event) and `states/catalogs/` (the
catalog with event types and the cluster summary). Building the project twice from
the same record gives identical catalogs.

The wet-cell fraction controls how many hours count as wet over the whole domain;
on large or very wet domains a larger fraction keeps events at the domain scale
instead of merging into one long wet spell. The paper selects it per region with the
rule described in the paper (`scripts/diag_phi_candidates.py` evaluates the rule).

### 5.2 Generate and evaluate an ensemble

```bash
python scripts/ensemble_eval.py --project projects/saudi --members 100 --year 2020 \
    --save-members --out-dir output/saudi_v1
```

The defaults are the v1.0 configuration: month-conditioned semi-Markov sequencing
(`--condition-on month`), joint resampling of onset hour, duration, intensity and wet
area (`--couple`), onset alignment (`--snap`), nearest-analog retrieval from the 15
events (`--strategy nearest`) and the v1.0 sequencing conventions.
Member *i* uses a seed derived from *i*, so the first *k* members of a run do not depend
on the ensemble size. `--year` only sets the calendar of the synthetic year (2020 is a
leap year, so every member has 8784 hours).

| Option | Meaning |
|---|---|
| `--members` | ensemble size (the paper uses 100) |
| `--save-members` | keep per-member records under `members/`: the tokens with the sampler trace and the instantiation record, the re-extracted events, hourly wet-cell counts and domain means, annual maxima, per-member statistics |
| `--skip-metrics` | generate (and with `--save-members` keep) the members without the evaluation |
| `--scores core` | skip the spatial-structure diagnostics (faster); all other scores equal a full run |
| `--no-figures` | write `report.md` without figures |
| `--obs`, `--obs-years` | evaluate against another record or a held-out block of years (cross-validation) |
| `--legacy-sequencing` | the sequencing conventions of the pre-v1.0 runs, for comparison |
| `--tail-rule`, `--transpose`, `--augment` | the experimental upper-tail options (off by default; see below) |

`python scripts/ensemble_eval.py --help` lists every option with its default.

Outputs, in `--out-dir` (default `<project>/evaluation/<--out-name>`):

| File | Contents |
|---|---|
| `ensemble_metrics.json` | every score: hourly intensity distribution, wet fraction, monthly and diurnal cycles, event statistics, dry spells, spatial structure, extremes, each with the observed value, the observed interannual band and the synthetic ensemble band |
| `report.md`, `figures/` | a readable summary with band plots |
| `members/` | per-member records (with `--save-members`) |
| `run_provenance.json` | the command, the code version, the library versions, the seeds and the SHA-256 of the inputs (Sect. 8) |

The generated hourly fields themselves are not written by `ensemble_eval.py` (100
members of a 30 × 30 domain are 3 GB as float32). To obtain them, use Workflow B, or
`audit/revision/scripts/field_capture.py --root . --mode fields --out cubes.npz -- --project ...`,
which wraps the generator unchanged and saves the complete cubes.

**Upper-tail options (experimental).** For tokens above a peaks-over-threshold
magnitude, `--tail-rule` draws the field from a declustered pool of large observed
storms; `--transpose tail` shifts the drawn storm within the domain and `--augment
tail` applies an admissible grid symmetry and a bounded deformation. They are off in
v1.0 and evaluated in the paper's supplement. Their options are documented in
[pipeline_reference.md](pipeline_reference.md) (Sect. 10.3–10.4) and in
[methodology.md](methodology.md) (Sect. 8.3b–8.3d).

### 5.3 Benchmarks

`scripts/baselines.py` generates the benchmarks of the paper from the same project and
evaluates them with the same code:

```bash
python scripts/baselines.py --project projects/saudi --method resample --members 100 --year 2020 --out-name naive
python scripts/baselines.py --project projects/saudi --method markov   --members 100 --year 2020 --out-name markov
python scripts/baselines.py --project projects/saudi --method nsrp     --members 100 --year 2020 --out-name nsrp
```

`resample` places randomly drawn observed events with independent empirical gaps (no
typing, sequencing or conditioning); `markov` is a per-month first-order hourly wet/dry
chain that pastes observed wet fields; `nsrp` is a Neyman–Scott rectangular-pulses
model.

### 5.4 Cross-validation

`scripts/cv_blocked.py build-run --members 100` builds, for each region, four projects
that each withhold one six-year block (`--mask-years`) and evaluates each against its
withheld block (`--obs`, `--obs-years`). `summarize` collects the fold scores.

## 6. Workflow B: the YAML pipeline

`scripts/run_pipeline.py` runs every step from one YAML file and writes all
intermediate products, including the generated cube as NetCDF:

```bash
cp scripts/pipeline_config.example.yaml my_run.yaml     # edit input.path, dims, output.dir, ...
python scripts/run_pipeline.py -c my_run.yaml
```

`examples/quickstart/pipeline_saudi.yaml` is a ready example on the quick-start
record. The pipeline steps are I/O and normalization, event extraction, typing
(rule-based bins or k-means), semi-Markov fitting, sequence sampling with analog
retrieval, generation and evaluation, and optionally a peaks-over-threshold analysis
of areal extremes with design-storm templates. Every option and every output file is
described in [pipeline_reference.md](pipeline_reference.md).

The pipeline uses the same library as Workflow A, but it has its own configuration
defaults (for example rule-based typing and weighted-random analog selection in the
example file) and its own seeding. Use Workflow A to reproduce or extend the paper's
evaluation, and Workflow B to obtain generated fields and the intermediate products
for your own record.

## 7. Input data

**Requirements.** A 3-D cube (time, y, x) of hourly precipitation rates or hourly
accumulations in mm, on a regular grid, in NetCDF or Zarr, with a strictly increasing
hourly time axis without duplicates. Missing values (NaN) are tolerated, and an hour
with every cell missing counts as dry, but long holes distort the fitted dry spells
(`--max-fit-gap` of `ensemble_eval.py` excludes such gaps from the fit).
Several years are needed: the monthly conditioning fits one transition matrix and one
set of distributions per calendar month, and the evaluation compares the ensemble
with the observed interannual spread.

**GPM IMERG.** The paper uses the GPM IMERG Final Run V07 half-hourly product at 0.1°
(https://doi.org/10.5067/GPM/IMERG/3B-HH/07). Two routes produce hourly regional cubes:

1. *Download subsets from NASA GES DISC* (requires a free Earthdata account and a
   `~/.netrc` entry; see the header of the script):

   ```bash
   python scripts/download_imerg.py --regions amazon saudi europe --start-year 2001 --end-year 2024 --max-workers 4
   python scripts/check_imerg_downloads.py            # completeness report
   python scripts/consolidate_imerg.py --regions amazon saudi europe --freq hourly --out data/processed
   ```

   The half-hourly rates (mm/h) are multiplied by 0.5 h and summed to hourly totals.
   Region boxes are defined in `src/imerg_download/config.py`; add your own there.

2. *Crop a global hourly archive* that already exists on disk:

   ```bash
   python scripts/crop_global_imerg.py --global-root /path/to/GPM_3IMERGHH.07/Hourly \
       --regions amazon saudi europe --start-year 2001 --end-year 2024 --out data/processed
   python scripts/backfill_imerg_hours.py --processed-dir data/processed \
       --regions amazon saudi europe --max-workers 6   # fills missing hours from GES DISC (OPeNDAP)
   ```

The cubes of the paper were produced with route 2, from a global hourly archive that
the authors' research group pre-processed outside this repository (each hourly value is
the mean of the two half-hourly rates, labelled by the start of the hour, UTC); 126
hours of 2024 missing from it were filled with `backfill_imerg_hours.py`. The cubes are
archived in the data record, because route 1 gives slightly different values, by up to
about 5 × 10⁻⁴ mm, the quantization of the archive (see the data record's README). Use
the archived cubes to reproduce the paper.

## 8. Provenance records

Every ensemble run writes `run_provenance.json`, and every pipeline run
`provenance.json` and `PROVENANCE.md`. They record the full command line, the working
directory, the git commit of the code and whether the working tree had uncommitted
changes (with a hash of the changes), the Python and library versions, the seeds,
the resolved settings, and the size and SHA-256 of every input and output. A pipeline
run can be re-checked later:

```bash
python scripts/run_pipeline.py --verify output/run_001/provenance.json
```

## 9. Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `ModuleNotFoundError: rainforge_core` | run `pip install -e packages/core` in the active environment |
| `Project dir already exists` | `bootstrap_project.py` never overwrites; choose another `--project-id` or delete the directory |
| `Too few events (...) for N clusters` | the record is too short or the thresholds too strict; lower `--wet-fraction` or `--n-clusters` |
| one long event covers most of the record | the wet-cell fraction is too low for the domain; raise `--wet-fraction` |
| `KeyError` on the variable or dims | pass `--var`, `--time`, `--y`, `--x` (Workflow A) or `input.variable`, `input.dims` (Workflow B) |
| memory error on large domains | evaluate with `--scores core`, run fewer members per job and combine, or use a smaller domain |
| quick-start check reports small differences | library versions differ from `environment-lock.yml`; the generator is deterministic, but the last bits of some floating-point operations depend on the numpy/scipy/scikit-learn builds |

For the pipeline, the full traceback of a failed run is in `output.dir/pipeline.log`,
and `pipeline_summary.json` has the status of every step (exit code 0 = success,
1 = a step failed, 2 = bad arguments or configuration).
