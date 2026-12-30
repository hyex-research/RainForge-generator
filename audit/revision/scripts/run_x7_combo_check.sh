#!/usr/bin/env bash
# Pre-X7 combination check on large domains (2 members each):
#   ref_<dom>  : commit b693684 (no cache, no pre-sort), full scores, NOT pinned, numba default threads
#   full_<dom> : current commit, full scores, pinned single core, OMP/BLAS/MKL/numba = 1 thread
#   core_<dom> : current commit, --scores core, pinned single core, 1 thread
# check_x7_combo.py compares every shared value.
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"; OUT=$ROOT/audit/revision/x7_cost/combo; cd "$ROOT"
WT=${WT:?set WT to a git worktree of commit b693684}
PY=${PY:-python}
COMMON="--members 2 --year 2020 --no-figures"
mkdir -p "$OUT"; git rev-parse HEAD > "$OUT/commit.txt"; git -C "$WT" rev-parse HEAD > "$OUT/ref_commit.txt"
ref() {  # name project
  local d=$OUT/$1; mkdir -p "$d"
  ( export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=$WT/packages/core:$WT/scripts
    unset NUMBA_NUM_THREADS
    /usr/bin/time -v $PY $WT/scripts/ensemble_eval.py --project projects/$2 $COMMON --out-dir "$d" \
      > "$d/run.log" 2> "$d/time.txt" && touch "$d/_done" || touch "$d/_failed" ) &
}
new() {  # name core project [extra]
  local d=$OUT/$1 c=$2 p=$3; shift 3; mkdir -p "$d"
  ( export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 BLOSC_NTHREADS=1 NUMEXPR_NUM_THREADS=1 NUMBA_NUM_THREADS=1
    taskset -c $c /usr/bin/time -v $PY scripts/ensemble_eval.py --project projects/$p $COMMON --out-dir "$d" "$@" \
      > "$d/run.log" 2> "$d/time.txt" && touch "$d/_done" || touch "$d/_failed" ) &
}
ref ref_amazon9 expA_amazon9
new full_amazon9 6 expA_amazon9
new core_amazon9 12 expA_amazon9 --scores core
ref ref_europe6 expA_europe6
new full_europe6 7 expA_europe6
new core_europe6 13 expA_europe6 --scores core
wait; touch "$OUT/_all_done"
