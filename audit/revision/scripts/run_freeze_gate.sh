#!/usr/bin/env bash
# v1.0 freeze gate (generation only, 100 members): with the new defaults,
#   R0 = --legacy-sequencing  must equal runs_x1/<region>_R0  (= v5)
#   R3 = no sequencing flags  must equal runs/<region>_R3     (official, reusable)
#   R4 = --type-sampling month_marginal must equal runs/<region>_R4
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"; OUT=$ROOT/audit/revision/freeze_gate; cd "$ROOT"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 BLOSC_NTHREADS=1
declare -A PROJ=([amazon]=amazon_gap12 [saudi]=saudi_v3 [europe]=europe_v3)
COMMON="--members 100 --year 2020 --no-figures --save-members --skip-metrics"
declare -A CFG=([R0]="--legacy-sequencing" [R3]="" [R4]="--type-sampling month_marginal")
core=${CORE0:-24}
for run in R0 R3 R4; do for region in amazon saudi europe; do
  d=$OUT/${region}_${run}; mkdir -p "$d"
  ( taskset -c $core python scripts/ensemble_eval.py --project projects/${PROJ[$region]} $COMMON ${CFG[$run]} \
      --out-dir "$d" > "$d/run.log" 2>&1 && touch "$d/_done" || touch "$d/_failed" ) &
  core=$((core+1))
done; done
wait; touch "$OUT/_all_done"
