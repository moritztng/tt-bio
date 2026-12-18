#!/bin/bash
# bxf-esmf: trunk width probe, timed under benchlock so the ratio is a cell and not a loaded box.
set -u
cd /home/ttuser/.coworker/wt/bxf-esmf
export TT_VISIBLE_DEVICES=2 TT_BIO_LEASE_CARDS=2 TT_BIO_LEASE_HOLDER=worker:bxf-esmf
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
PY=/home/ttuser/tt-bio-dev/env/bin/python3
for m in esmfold2-fast esmfold2; do
  echo "=== $m $(date -u +%FT%TZ)"
  BENCHLOCK_WAIT_S=3000 /home/ttuser/.coworker/scripts/benchlock.sh worker:bxf-esmf -- \
    timeout 2400 $PY perf/bxf_esmf/width_trunk.py --model $m --batches 1,2 --repeat 3 \
      --out artifacts/bxf-esmf/width/trunk-$m.json
  echo "=== $m rc=$? $(date -u +%FT%TZ)"
done
echo ALLDONE
