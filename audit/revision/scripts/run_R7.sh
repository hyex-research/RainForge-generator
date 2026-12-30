#!/usr/bin/env bash
# R7 (phase timing on R3), generation only, same member store as runs_x1.
# Gate first (GATE=1): 3 members of R0 and R3 with the current code must equal runs_x1.
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
OUT=$ROOT/audit/revision/runs_r7
cd "$ROOT"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 BLOSC_NTHREADS=1
declare -A PROJ=([amazon]=amazon_gap12 [saudi]=saudi_v3 [europe]=europe_v3)
COMMON="--year 2020 --condition-on month --couple --snap --no-figures --save-members --skip-metrics"
R3="--gap-convention dry_hours --gap-month first_dry_hour --transition-pairs adjacent --transition-month destination --empty-row month_marginal --sequence-order destination"
R7="$R3 --timing phase --phase-windows 0,1,2,3,4,6 --phase-min-pool 10"
core=${CORE0:-24}
if [ "${GATE:-0}" = 1 ]; then
  for run in R0 R3; do
    cfg=""; [ $run = R3 ] && cfg="$R3"
    for region in amazon saudi europe; do
      d=$OUT/_gate/${region}_${run}; mkdir -p "$d"
      ( taskset -c $core python scripts/ensemble_eval.py --project projects/${PROJ[$region]} --members 3 \
          $COMMON $cfg --out-dir "$d" > "$d/run.log" 2>&1 && touch "$d/_done" || touch "$d/_failed" ) &
      core=$((core+1))
    done
  done
  wait; touch "$OUT/_gate/_all_done"; exit 0
fi
for region in amazon saudi europe; do
  d=$OUT/${region}_R7; mkdir -p "$d"
  [ -f "$d/_done" ] && { core=$((core+1)); continue; }
  ( taskset -c $core python scripts/ensemble_eval.py --project projects/${PROJ[$region]} --members 100 \
      $COMMON $R7 --out-dir "$d" > "$d/run.log" 2>&1 && touch "$d/_done" || touch "$d/_failed" ) &
  core=$((core+1))
done
wait
touch "$OUT/_all_done"
