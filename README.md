# RainForge v1.0

RainForge is an observation-based stochastic space–time precipitation generator.
From an hourly gridded precipitation record it builds a library of observed storm
events, fits a seasonally and diurnally conditioned semi-Markov model of event
types and dry intervals, and generates continuous synthetic hourly fields by
placing observed storm fields along newly sampled event sequences. The fields keep
the spatial structure and evolution of observed storms while the sequence of
storms, their timing and the dry spells between them are new.

This repository holds the version described and evaluated in

> Ma, J., Bangalath, H. K., Wang, X., Huser, R., Sainsbury-Dale, M., and Beck, H.:
> RainForge v1.0: an observation-based stochastic space–time precipitation
> generator, submitted to Geoscientific Model Development.

| | |
|---|---|
| Code archive | every release of this repository is archived on Zenodo; v1.0.0 is the version described in the paper |
| Data and reproduction archive | https://doi.org/10.5281/zenodo.25793211 |
| Licence | MIT (see [`LICENSE`](LICENSE)) |

## Contents

```
packages/core/            rainforge_core: the generator library (I/O, events, typing,
                          semi-Markov model, retrieval, instantiation, evaluation) and its tests
scripts/                  command-line tools: IMERG download and preparation, project
                          build, ensemble generation and evaluation, benchmarks, the
                          manuscript experiments, figures and tables
audit/revision/scripts/   drivers and post-processing of the manuscript evaluation runs
paper/v6/audit/           table generator of the manuscript
src/imerg_download/       GPM IMERG download and preparation helpers
examples/quickstart/      a three-minute example with a check against the published run
tools/                    checks of a reproduction against the archived runs and results
docs/                     user guide, configuration reference, methodology, reproduction guide
```

## Installation

RainForge is pure Python (3.10 or later; tested with 3.11 on Linux).

```bash
git clone https://github.com/hyex-research/RainForge-generator.git RainForge
cd RainForge
conda env create -f environment.yml          # or: environment-lock.yml for the exact versions
conda activate rainforge
pip install -e packages/core
pytest packages/core/tests -q                # about 320 tests, one to two minutes
```

## Quick start

```bash
bash examples/quickstart/run_quickstart.sh
```

builds a RainForge project from 24 years of hourly IMERG precipitation over central
Saudi Arabia (30 × 30 cells at 0.1°), generates and evaluates a small ensemble with
the v1.0 configuration and checks that the first three synthetic years are
identical, bit for bit, to the first three members of the run reported in the
paper. See [examples/quickstart/README.md](examples/quickstart/README.md).

## Documentation

- [docs/user_guide.md](docs/user_guide.md): installation, the two ways to run the
  generator, preparing your own data, outputs and provenance records
- [docs/pipeline_reference.md](docs/pipeline_reference.md): every option of the
  YAML-driven pipeline (`scripts/run_pipeline.py`)
- [docs/methodology.md](docs/methodology.md): the algorithms in detail
- [docs/reproducing_the_paper.md](docs/reproducing_the_paper.md): how every figure,
  table and number of the manuscript is produced, and how to rerun it
- [packages/core/TESTING.md](packages/core/TESTING.md): the test suite

## Citation

If you use RainForge, please cite the paper above and the Zenodo archive of the
release you use; `CITATION.cff` has the details.

## Data

The evaluation uses the GPM IMERG Final Run V07 half-hourly product (Huffman et al.,
2023, https://doi.org/10.5067/GPM/IMERG/3B-HH/07), distributed by NASA GES DISC.
The hourly regional cubes used in the paper are archived in the data record.
