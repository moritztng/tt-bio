#!/bin/bash
# bxf-esmf: one device fold with ws_lut2 armed (no packer feature) to confirm 3fb142a1c JITs and folds.
# Correctness only, not timed. qb1 card 1 (idle, no open handles at launch).
set -u
cd /home/ttuser/.coworker/wt/bxf-esmf
export TT_VISIBLE_DEVICES=1 TT_BIO_LEASE_CARDS=1 TT_BIO_LEASE_HOLDER=worker:bxf-esmf
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
PY=/home/ttuser/tt-bio-dev/env/bin/python3
for m in esmfold2-fast; do
  echo "=== $m ws_lut2 $(date -u +%FT%TZ) git $(git rev-parse --short HEAD)"
  timeout 1500 $PY perf/bxf_esmf/rate.py --model $m --levers ws_lut2 --warmup 1 --duration-s 1 --max-folds 1 \
    --label lut2-$m --out artifacts/bxf-esmf/lut2/$m.json
  echo "=== rc=$? $(date -u +%FT%TZ)"
done
echo ALLDONE
