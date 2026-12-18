#!/bin/bash
set -u
WT=/home/ttuser/.coworker/wt/bzx-trunk-kern
cd "$WT" || exit 1
OUTD="$WT/perf/bzx_trunk_kern/out/chain2"
mkdir -p "$OUTD"
export TT_VISIBLE_DEVICES=2 TT_BIO_LEASE_CARDS=2 TT_BIO_LEASE_HOLDER=worker:bzx-trunk-kern
export BENCHLOCK_WAIT_S=28800
export BENCHLOCK_LOAD_WAIT_S=28800
echo "=== chain2 launch $(date -u +%FT%TZ) pid=$$ host=$(hostname) head=$(git rev-parse --short HEAD) ==="
/home/ttuser/.coworker/scripts/benchlock.sh worker:bzx-trunk-kern -- "$WT/perf/bzx_trunk_kern/chain2_inner.sh"
rc=$?
echo "rc=$rc $(date -u +%FT%TZ)" > "$OUTD/DONE"
echo "=== chain2 ALL DONE rc=$rc $(date -u +%FT%TZ) ==="
