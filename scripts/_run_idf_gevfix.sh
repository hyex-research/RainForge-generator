#!/bin/bash
# Recompute the IDF diagnostic (scripts/diag_idf.py) with the converged GEV fitter
# (rainforge_core.evaluation.fit_gev, 2026-12-08), from the saved annual maxima:
# no member is regenerated.
#   nested expA domains: the old idf_data.json is kept as idf_data_20261203_unconverged.json,
#                        then overwritten
#   adopted 3-degree projects (the paper's): written to idf_data_gevfix.json, to be compared
#                        with the paper's idf_data.json before anything is replaced
# Launch detached:  setsid nohup bash scripts/_run_idf_gevfix.sh > logs/idf_gevfix_driver.log 2>&1 < /dev/null &
# Done when projects/expA/_idf_gevfix_done exists (it holds the exit codes).
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
MARK=projects/expA/_idf_gevfix_done
rm -f "$MARK"
pids=(); names=()
for p in expA_saudi6 expA_saudi9 expA_europe6 expA_europe9 expA_amazon6 expA_amazon9; do
  bak=projects/$p/idf/idf_data_20261203_unconverged.json
  [ -f "$bak" ] || cp projects/$p/idf/idf_data.json "$bak"
  python scripts/diag_idf.py --project projects/$p --from-saved > logs/idf_gevfix_$p.log 2>&1 &
  pids+=($!); names+=($p)
done
for p in amazon_gap12 europe_v3 saudi_v3; do
  python scripts/diag_idf.py --project projects/$p --from-saved --tag _gevfix > logs/idf_gevfix_$p.log 2>&1 &
  pids+=($!); names+=($p)
done
echo "[$(date +%H:%M)] started ${names[*]}"
status=""
for i in "${!pids[@]}"; do
  wait "${pids[$i]}"; status="$status ${names[$i]}=$?"
done
echo "[$(date +%H:%M)] done:$status"
echo "$status" > "$MARK"
