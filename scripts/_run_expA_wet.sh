#!/bin/bash
# Experiment A in Europe and the Amazon: build -> run -> metrics -> report, both regions in parallel.
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 BLOSC_NTHREADS=1
run_region() {
  set -e
  r=$1
  echo "[$(date +%H:%M)] build";   python scripts/expA_domain_size.py build   --region $r
  echo "[$(date +%H:%M)] run";     python scripts/expA_domain_size.py run     --region $r
  echo "[$(date +%H:%M)] metrics"; python scripts/expA_domain_size.py metrics --region $r
  echo "[$(date +%H:%M)] report";  python scripts/expA_domain_size.py report  --region $r
  echo "[$(date +%H:%M)] done"
}
( run_region europe ) > logs/expA_europe_driver.log 2>&1 &
p1=$!
( run_region amazon ) > logs/expA_amazon_driver.log 2>&1 &
p2=$!
wait $p1; e1=$?
wait $p2; e2=$?
echo "europe exit $e1, amazon exit $e2"
tail -4 logs/expA_europe_driver.log logs/expA_amazon_driver.log
echo "europe $e1 amazon $e2" > projects/expA/_wet_done
