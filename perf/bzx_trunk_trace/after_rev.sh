#!/usr/bin/env bash
# Runs the same-shape reversed-sequence check on card 2 once smoke_d262.sh is done.
WT=/home/ttuser/.coworker/wt/bzx-trunk-trace; OUT=$WT/perf/bzx_trunk_trace
cd "$WT" || exit 1
while [ ! -e "$OUT/SMOKE_REV_DONE" ]; do sleep 20; done
export PYTHONPATH="$WT" TT_VISIBLE_DEVICES=2 TT_BIO_LEASE_CARDS=2 TT_BIO_LEASE_HOLDER=worker:bzx-trunk-trace
echo "=== SHALLOW $(date -u +%FT%TZ) head=$(git rev-parse --short HEAD) ==="
timeout 1500 /home/ttuser/tt-bio-dev/env/bin/python3 "$OUT/smoke_shallow.py"; echo "$(date -u +%TZ) shallow rc=$?"
date -u +%FT%TZ > "$OUT/SMOKE_SHALLOW_DONE"
