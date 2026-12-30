#!/usr/bin/env bash
# The 24-member column of the ensemble-size table (Supp. Table S4) as the FIRST 24
# members of the reported 100-member ensembles (member m uses seed m in both), so
# both columns come from one set of runs with the current code. The June 2026
# 24-member runs (ensemble_gap12 / ensemble_v3 / baseline_*) are not used.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
for p in amazon_gap12 saudi_v3 europe_v3; do
  $PY scripts/ensemble_eval.py --project projects/$p --members 24 --condition-on month --couple \
      --out-name ensemble_n24 --no-figures > logs/n24_ens_$p.log 2>&1 &
  for m in resample markov nsrp; do
    $PY scripts/baselines.py --project projects/$p --method $m --members 24 \
        --out-name baseline_${m}_n24 > logs/n24_base_${m}_$p.log 2>&1 &
  done
done
wait; echo "n24 finished"
