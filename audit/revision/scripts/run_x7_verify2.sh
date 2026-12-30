#!/usr/bin/env bash
# X7 cost, step 2: identity checks and timings for the pre-sorted observed sample and --scores core.
#  V1 saudi_R3_core_m100  : 100 members, --scores core  -> retained leaves must equal runs/saudi_R3 (official)
#  V2 amazon3_full_m10    : 10 members, full scores     -> every leaf must equal pilots/amazon3_m10_cache
#  T* <region>_<scope>_m10: timings, full vs core, at the planned load (2 processes per CCD)
# Single-threaded: OMP/BLAS/numba = 1 thread, one pinned core each; /usr/bin/time -v.
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"; OUT=$ROOT/audit/revision/x7_cost/verify2; cd "$ROOT"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 BLOSC_NTHREADS=1 NUMEXPR_NUM_THREADS=1 NUMBA_NUM_THREADS=1
COMMON="--year 2020 --no-figures"
run() {  # name core members project [extra...]
  local name=$1 core=$2 n=$3 proj=$4; shift 4
  local d=$OUT/$name; mkdir -p "$d"
  ( taskset -c $core /usr/bin/time -v ${PY:-python} scripts/ensemble_eval.py --project projects/$proj --members $n \
      $COMMON --out-dir "$d" "$@" > "$d/run.log" 2> "$d/time.txt" && touch "$d/_done" || touch "$d/_failed" ) &
}
run saudi_R3_core_m100 0  100 saudi_v3     --scores core
run amazon3_full_m10   1  10  amazon_gap12
run amazon3_core_m10   6  10  amazon_gap12 --scores core
run saudi_full_m10     7  10  saudi_v3
run saudi_core_m10     12 10  saudi_v3     --scores core
run europe_full_m10    13 10  europe_v3
run europe_core_m10    18 10  europe_v3    --scores core
run amazon9_core_m10   19 10  expA_amazon9 --scores core
wait; touch "$OUT/_all_done"
