#!/usr/bin/env bash
# One-factor sensitivity of the upper-tail rule, with the CURRENT code and defaults.
# Every variant changes exactly one setting against the adopted rule (tail rule on,
# least-used draw, tail-only transposition: uniform shift among the admissible ones,
# retained >= 0.85 and fabricated <= 0.15, climatology multiplier, mirrored fill;
# variants: admissible symmetry + bounded deformation, nearest-neighbour).
# projects/<p>/evaluation/tail_tail_n100 is the adopted reference (scripts/exp_tail_diversity.py).
# Outputs: projects/<p>/evaluation/tailsens_<variant>_n100/ensemble_metrics.json
# Read by: scripts/make_tail_tables.py -> Supplement S9 / Tables S10-S11.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1} OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p logs
declare -A VAR=(
  [independent]="--tail-draw independent"                 # every large token draws on its own
  [noshift]="--transpose off"                             # rule without transposition
  [kernel]="--shift-placement kernel --shift-radius-mode fixed --shift-km-tail 50"   # earlier placement: Gaussian kernel in a 50-km radius
  [climoff]="--shift-climatology off"                     # no climatology multiplier
  [retained70]="--shift-min-retained 0.70"                # looser bound: 30% may leave / be filled
  [zerofill]="--shift-fill zero"                          # vacated strip left dry
  [novariants]="--augment off"                            # no symmetry, no deformation
  [nosymmetry]="--augment-symmetry off"                   # deformation only
  [nowarp]="--augment-warp off"                           # symmetry only
  [warpmax]="--augment-warp max"                          # always the largest admissible deformation
  [hourly]="--tail-duration token"                        # hourly nearest-neighbour resampling of tail analogs
  [alpha2nomag]="--tail-magnitude-weight 0"               # adopted bound, no magnitude term
  [alpha15]="--tail-alpha-max 1.5 --tail-magnitude-weight 0"   # tighter factor bound, no magnitude term
)
for p in amazon_gap12 saudi_v3 europe_v3; do
  for v in "${!VAR[@]}"; do
    $PY scripts/ensemble_eval.py --project projects/$p --members 100 --condition-on month \
        --top-k 15 --strategy nearest --no-figures --tail-rule --transpose tail ${VAR[$v]} \
        --out-name tailsens_${v}_n100 > logs/tailsens_${v}_$p.log 2>&1 &
  done
done
wait
echo "tail sensitivity finished"
for f in logs/tailsens_*.log; do grep -qE "Traceback|Error" "$f" && echo "  PROBLEM in $f"; done
