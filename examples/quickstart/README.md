# Quick start

```bash
bash examples/quickstart/run_quickstart.sh
```

runs three steps from the repository root (about three minutes on one core, peak
memory about 5 GB):

1. **Build a project** from `data/saudi_hourly.nc`: 24 years (2001–2024) of hourly GPM
   IMERG V07 precipitation over central Saudi Arabia (45–48° E, 23.5–26.5° N; 30 × 30
   cells at 0.1°), the input of the paper for this region. Events are extracted with the
   paper's settings (wet threshold 0.1 mm/h, at least 2 % of the cells wet, dry gaps of
   up to 12 h bridged) and typed into 8 classes. Output: `output/quickstart/saudi/`.
2. **Generate and evaluate** five synthetic years of 2020 with the v1.0 configuration
   (the defaults of `scripts/ensemble_eval.py`), against the full 24-year record.
   Output: `output/quickstart/ensemble/` with `ensemble_metrics.json`, `report.md`,
   `figures/`, the per-member records in `members/` and `run_provenance.json`.
3. **Check** that members 0–2 are identical to members 0–2 of the paper's 100-member
   run of the default model (`expected/`, taken from
   `audit/revision/runs/saudi_R3/members` of the data record): the hourly domain-mean
   precipitation, the hourly number of wet cells and the full event sequence.

Expected end of the output:

```text
PASS  hourly domain-mean precipitation: members 0-2 identical to the published run
PASS  hourly number of wet cells: members 0-2 identical to the published run
PASS  event sequence: 168 tokens of members 0-2 identical (58 columns)
Quick start reproduces the published run.
```

Bitwise identity is expected with the package versions of `environment-lock.yml`.
With other versions of numpy, scipy, pandas or scikit-learn the last bits of some
results can differ; the check then reports the largest difference.

Variables: `MEMBERS=20 bash examples/quickstart/run_quickstart.sh` for a larger
ensemble, `OUT=...` for another output directory, `PY=...` for another interpreter.

## The single-run pipeline on the same record

```bash
python scripts/run_pipeline.py -c examples/quickstart/pipeline_saudi.yaml
```

runs the YAML pipeline (user guide, Sect. 6) on the same record and writes every
intermediate product and the generated cubes to `output/pipeline_saudi/`.
