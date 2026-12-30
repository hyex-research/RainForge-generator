#!/usr/bin/env bash
# X7 cost, step 3: timings for the remaining run classes (10 members, one process per CCD, low load).
#  tail_full_m10    upper-tail mode "tail" (--tail-rule --transpose tail), full scores
#  cv1_core_m10     four-fold CV, fold 1 (2001-2006 held out), --scores core
#  amazon6_core_m10 6-degree domain, --scores core
#  saudi9_core_m10  9-degree domain (dry region), --scores core
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"; OUT=$ROOT/audit/revision/x7_cost/verify3; cd "$ROOT"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 BLOSC_NTHREADS=1 NUMEXPR_NUM_THREADS=1 NUMBA_NUM_THREADS=1
PY=${PY:-python}
run() {  # name core project [extra...]
  local name=$1 core=$2 proj=$3; shift 3
  local d=$OUT/$name; mkdir -p "$d"
  ( taskset -c $core /usr/bin/time -v $PY scripts/ensemble_eval.py --project projects/$proj --members 10 \
      --year 2020 --no-figures --out-dir "$d" "$@" > "$d/run.log" 2> "$d/time.txt" && touch "$d/_done" || touch "$d/_failed" ) &
}
run tail_full_m10    0  amazon_gap12 --top-k 15 --strategy nearest --tail-rule --transpose tail
run cv1_core_m10     6  amazon_cv1   --obs data/processed/amazon_hourly.nc --obs-years 2001-2006 --max-fit-gap 8760.0 --scores core
run amazon6_core_m10 12 expA_amazon6 --scores core
run saudi9_core_m10  18 expA_saudi9  --scores core
wait; touch "$OUT/_all_done"
