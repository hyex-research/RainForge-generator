#!/usr/bin/env bash
# Fast pass of R0-R4 (generation + per-member data only, --skip-metrics). See audit/revision/preregistration.md). One run per region and
# configuration, each pinned to one core; a marker file per finished run.
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
OUT=$ROOT/audit/revision/runs_fast
cd "$ROOT"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 BLOSC_NTHREADS=1

declare -A PROJ=([amazon]=amazon_gap12 [saudi]=saudi_v3 [europe]=europe_v3)
COMMON="--members 100 --year 2020 --condition-on month --couple --snap --no-figures --save-members --skip-metrics"
R1="--gap-convention dry_hours"
declare -A CFG=(
  [R0]=""
  [R1]="$R1"
  [R2]="$R1 --transition-pairs adjacent --transition-month origin --empty-row month_marginal"
  [R3]="$R1 --gap-month first_dry_hour --transition-pairs adjacent --transition-month destination --empty-row month_marginal --sequence-order destination"
  [R4]="$R1 --gap-month first_dry_hour --transition-pairs adjacent --transition-month destination --empty-row month_marginal --sequence-order destination --type-sampling month_marginal"
)

core=${CORE0:-24}
for run in R0 R1 R2 R3 R4; do
  for region in amazon saudi europe; do
    d=$OUT/${region}_${run}
    mkdir -p "$d"
    [ -f "$d/_done" ] && { core=$((core+1)); continue; }
    ( taskset -c $core python scripts/ensemble_eval.py --project projects/${PROJ[$region]} \
        $COMMON ${CFG[$run]} --out-dir "$d" > "$d/run.log" 2>&1 \
      && touch "$d/_done" || touch "$d/_failed" ) &
    core=$((core+1))
  done
done
wait
touch "$OUT/_all_done"
