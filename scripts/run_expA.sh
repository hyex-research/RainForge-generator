#!/usr/bin/env bash
# Experiment A (domain size), end to end. Steps are skipped when their output exists.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 BLOSC_NTHREADS=1
mkdir -p logs projects/expA
echo "[A] waiting for the 6- and 9-degree cubes"
until [ -f data/processed/saudi6_hourly.nc ] && [ -f data/processed/saudi9_hourly.nc ] && ! pgrep -f "[c]rop_global_imerg" >/dev/null; do sleep 60; done
echo "[A] backfill missing hours (as for the 3-degree cube)"
$PY scripts/backfill_imerg_hours.py --processed-dir data/processed --regions saudi6 saudi9 --max-workers 6 \
    > logs/expA_backfill.log 2>&1 || echo "[A] WARNING: backfill failed, see logs/expA_backfill.log"
echo "[A] phi";     $PY scripts/expA_domain_size.py phi     || exit 1
echo "[A] build";   $PY scripts/expA_domain_size.py build   || exit 1
echo "[A] run";     $PY scripts/expA_domain_size.py run     || exit 1
echo "[A] metrics"; $PY scripts/expA_domain_size.py metrics --domains 6deg 9deg > logs/expA_metrics_69.log 2>&1 || exit 1
until [ -f projects/expA/metrics_3deg.json ] && ! pgrep -f "[e]xpA_domain_size.py metrics --domains 3deg" >/dev/null; do sleep 30; done
echo "[A] report";  $PY scripts/expA_domain_size.py report  || exit 1
echo "[A] finished"
