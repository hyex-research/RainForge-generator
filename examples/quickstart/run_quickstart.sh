#!/usr/bin/env bash
# RainForge quick start.
#   1. build a project from 24 years (2001-2024) of hourly IMERG precipitation over
#      central Saudi Arabia (30 x 30 cells at 0.1 deg), with the extraction settings
#      of the paper;
#   2. generate and evaluate a small ensemble with the v1.0 configuration
#      (the defaults of scripts/ensemble_eval.py);
#   3. check the first three synthetic years against the run reported in the paper.
# Environment variables: PY (python interpreter), OUT (output directory),
# MEMBERS (ensemble size, default 5; at least 3 for the check).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
PY=${PY:-python}
OUT=${OUT:-output/quickstart}
MEMBERS=${MEMBERS:-5}
mkdir -p "$OUT"

if [ ! -f "$OUT/saudi/project.json" ]; then
  echo "== 1/3 build the project"
  "$PY" scripts/bootstrap_project.py --raw examples/quickstart/data/saudi_hourly.nc \
      --threshold 0.1 --min-duration 1 --max-gap 12 --wet-fraction 0.02 --n-clusters 8 \
      --projects-root "$OUT" --project-id saudi
fi

echo "== 2/3 generate and evaluate $MEMBERS synthetic years"
"$PY" scripts/ensemble_eval.py --project "$OUT/saudi" --members "$MEMBERS" --year 2020 \
    --save-members --out-dir "$OUT/ensemble"

echo "== 3/3 compare with the published run"
"$PY" examples/quickstart/check_quickstart.py "$OUT/ensemble/members"
