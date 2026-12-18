#!/bin/bash
set -u
WT=/home/ttuser/.coworker/wt/bxf-esmf
PY=/home/ttuser/tt-bio-dev/env/bin/python3
mkdir -p "$WT/artifacts/bxf-esmf/chain"
LOG=$WT/artifacts/bxf-esmf/chain/run.log
cd "$WT" || exit 1
echo "=== chain probe start $(date -u +%FT%TZ) pid=$$ git $(git rev-parse --short HEAD) ===" >> "$LOG"
export TT_VISIBLE_DEVICES=3 TT_BIO_LEASE_CARDS=3 TT_BIO_LEASE_HOLDER=worker:bxf-esmf
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTHONPATH="$WT"
timeout 5400 "$PY" perf/bxf_esmf/probe_t1b8_chain.py >> "$LOG" 2>&1
echo "=== chain probe rc=$? $(date -u +%FT%TZ) ===" >> "$LOG"
