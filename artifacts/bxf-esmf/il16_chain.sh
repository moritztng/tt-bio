#!/bin/bash
# bxf-esmf: after the accuracy grade frees qb1 card 3, pull the branch and run the IL=16 bfp8 T1 gather
# correctness probe (untimed, so the card's clock does not matter).
set -u
WT=/home/ttuser/.coworker/wt/bxf-esmf
PY=/home/ttuser/tt-bio-dev/env/bin/python3
LOG=$WT/artifacts/bxf-esmf/il16/run.log
cd "$WT" || exit 1
mkdir -p "$WT/artifacts/bxf-esmf/il16"
echo "=== il16 chain start $(date -u +%FT%TZ) pid=$$ waiting on grade pid 1976875 ===" >> "$LOG"
while kill -0 1976875 2>/dev/null; do sleep 60; done
echo "=== grade gone $(date -u +%FT%TZ), pulling ===" >> "$LOG"
git fetch -q origin wk/bxf-esmf >> "$LOG" 2>&1
git merge --ff-only -q FETCH_HEAD >> "$LOG" 2>&1 || { echo "=== MERGE FAILED, stopping ===" >> "$LOG"; exit 1; }
echo "=== at $(git rev-parse --short HEAD) ===" >> "$LOG"
export TT_VISIBLE_DEVICES=3 TT_BIO_LEASE_CARDS=3 TT_BIO_LEASE_HOLDER=worker:bxf-esmf
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTHONPATH="$WT"
timeout 3600 "$PY" perf/bxf_esmf/probe_t1b8_il16.py >> "$LOG" 2>&1
echo "=== il16 probe rc=$? $(date -u +%FT%TZ) ===" >> "$LOG"
