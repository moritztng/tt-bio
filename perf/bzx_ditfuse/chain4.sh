#!/bin/bash
set -u
WT=/home/ttuser/.coworker/wt/bzx-dit-fuse
cd "$WT" || exit 1
OUTD="$WT/perf/bzx_ditfuse/out/final_bench_b184"
mkdir -p "$OUTD"
export TT_VISIBLE_DEVICES=1 TT_BIO_LEASE_CARDS=1 TT_BIO_LEASE_HOLDER=worker:bzx-dit-fuse
export BENCHLOCK_WAIT_S=28800
export BENCHLOCK_LOAD_WAIT_S=28800
echo "=== chain4 launch $(date -u +%FT%TZ) pid=$$ head=$(git rev-parse --short HEAD) ==="
/home/ttuser/.coworker/scripts/benchlock.sh worker:bzx-dit-fuse -- "$WT/perf/bzx_ditfuse/chain4_inner.sh"
rc=$?
echo "rc=$rc $(date -u +%FT%TZ)" > "$OUTD/DONE"
echo "=== chain4 ALL DONE rc=$rc $(date -u +%FT%TZ) ==="
