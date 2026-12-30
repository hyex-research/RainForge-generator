#!/usr/bin/env bash
# R5/R6 (X1b, X1c on R3) plus R0 and R3 re-generated with the extended member
# store (cell dry spells, cell annual maxima). Generation only (--skip-metrics).
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
OUT=$ROOT/audit/revision/runs_x1
cd "$ROOT"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 BLOSC_NTHREADS=1
declare -A PROJ=([amazon]=amazon_gap12 [saudi]=saudi_v3 [europe]=europe_v3)
COMMON="--members 100 --year 2020 --condition-on month --couple --snap --no-figures --save-members --skip-metrics"
R3="--gap-convention dry_hours --gap-month first_dry_hour --transition-pairs adjacent --transition-month destination --empty-row month_marginal --sequence-order destination"
declare -A CFG=([R0]="" [R3]="$R3" [R5]="$R3 --snap-rule min_dry" [R6]="$R3 --snap-rule redraw --snap-redraw-max 10")
core=${CORE0:-24}
for run in R0 R3 R5 R6; do
  for region in amazon saudi europe; do
    d=$OUT/${region}_${run}; mkdir -p "$d"
    [ -f "$d/_done" ] && { core=$((core+1)); continue; }
    ( taskset -c $core python scripts/ensemble_eval.py --project projects/${PROJ[$region]} \
        $COMMON ${CFG[$run]} --out-dir "$d" > "$d/run.log" 2>&1 \
      && touch "$d/_done" || touch "$d/_failed" ) &
    core=$((core+1))
  done
done
wait
touch "$OUT/_all_done"
