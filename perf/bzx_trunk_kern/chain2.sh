#!/bin/bash
set -u
WT=/home/ttuser/.coworker/wt/bzx-trunk-kern
cd "$WT" || exit 1
OUTD="$WT/perf/bzx_trunk_kern/out/chain2"
mkdir -p "$OUTD"
export TT_VISIBLE_DEVICES=2 TT_BIO_LEASE_CARDS=2 TT_BIO_LEASE_HOLDER=worker:bzx-trunk-kern
# Bounded hold: benchlock takes the flock BEFORE it waits for a quiet box, so a long
# load wait starves every other row. Wait a short while, give the lock back, retry.
export BENCHLOCK_WAIT_S=7200
export BENCHLOCK_LOAD_WAIT_S=1200

echo "=== chain2 launch $(date -u +%FT%TZ) pid=$$ host=$(hostname) head=$(git rev-parse --short HEAD) ==="
rc=76
for attempt in $(seq 1 14); do
  echo "=== chain2 attempt $attempt $(date -u +%FT%TZ) loadavg=$(cut -d' ' -f1-3 /proc/loadavg) ==="
  /home/ttuser/.coworker/scripts/benchlock.sh worker:bzx-trunk-kern -- "$WT/perf/bzx_trunk_kern/chain2_inner.sh"
  rc=$?
  # 76 = the box was not quiet enough to measure; every other code is a real result.
  [ "$rc" -ne 76 ] && break
  echo "=== chain2 attempt $attempt gave up on a hot box, lock released, retrying $(date -u +%FT%TZ) ==="
  sleep 420
done
echo "rc=$rc $(date -u +%FT%TZ)" > "$OUTD/DONE"
echo "=== chain2 ALL DONE rc=$rc $(date -u +%FT%TZ) ==="
