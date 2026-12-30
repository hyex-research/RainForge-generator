#!/usr/bin/env bash
# X7 cost pilots (frozen v1.0 config = defaults). Single-threaded, pinned cores, /usr/bin/time -v.
#  verify_saudi_R3_cache : 100 members, full metrics, observed-side cache -> must equal runs/saudi_R3
#  <dom>_m10_{nocache,cache} : 10 members, full metrics; nocache = commit b693684 (worktree), cache = current tree
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"; OUT=$ROOT/audit/revision/x7_cost/pilots; cd "$ROOT"
WT=${WT:?set WT to a git worktree of commit b693684}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 BLOSC_NTHREADS=1 NUMEXPR_NUM_THREADS=1
COMMON="--year 2020 --no-figures"
run() {  # name core nocache|cache members project [extra...]
  local name=$1 core=$2 mode=$3 n=$4 proj=$5; shift 5
  local d=$OUT/$name; mkdir -p "$d"
  if [ "$mode" = nocache ]; then
    ( cd "$ROOT" && PYTHONPATH=$WT/packages/core:$WT/scripts taskset -c $core /usr/bin/time -v \
        python $WT/scripts/ensemble_eval.py --project projects/$proj --members $n $COMMON --out-dir "$d" "$@" \
        > "$d/run.log" 2> "$d/time.txt" && touch "$d/_done" || touch "$d/_failed" ) &
  else
    ( cd "$ROOT" && taskset -c $core /usr/bin/time -v python -m cProfile -o "$d/profile.prof" \
        scripts/ensemble_eval.py --project projects/$proj --members $n $COMMON --out-dir "$d" "$@" \
        > "$d/run.log" 2> "$d/time.txt" && touch "$d/_done" || touch "$d/_failed" ) &
  fi
}
run verify_saudi_R3_cache 24 cache 100 saudi_v3
run amazon3_m10_nocache 25 nocache 10 amazon_gap12
run amazon3_m10_cache   26 cache   10 amazon_gap12
run amazon6_m10_nocache 27 nocache 10 expA_amazon6
run amazon6_m10_cache   28 cache   10 expA_amazon6
run amazon9_m10_nocache 29 nocache 10 expA_amazon9
run amazon9_m10_cache   30 cache   10 expA_amazon9
wait; touch "$OUT/_all_done"
