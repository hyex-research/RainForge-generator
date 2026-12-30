#!/usr/bin/env bash
# After runs_r7/_all_done: R7 analysis + §7 decision, IDF for R7, unified IDF table, dependence bootstrap.
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"; cd "$ROOT"
R=audit/revision/results_r7
( taskset -c 36 python audit/revision/scripts/analyze_R7.py > $R/analyze_R7.log 2>&1; echo "exit $?" >> $R/analyze_R7.log ) &
( IDF_RUNBASE=audit/revision/runs_r7 IDF_OUT=audit/revision/results_r7 taskset -c 37 python audit/revision/scripts/idf_runs.py R7 > $R/idf_R7.log 2>&1; echo "exit $?" >> $R/idf_R7.log
  python audit/revision/scripts/idf_unified.py > $R/idf_unified.log 2>&1 ) &
( taskset -c 38 python audit/revision/scripts/dep_bootstrap.py > audit/revision/results/dep_bootstrap.log 2>&1; echo "exit $?" >> audit/revision/results/dep_bootstrap.log ) &
wait; touch $R/_post_done
