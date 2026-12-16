#!/bin/bash
# bzx-triatt-qkv chain1 (card 0): R4a op probe at 512 under benchlock, 8 interleaved reps x 16 calls, then a repeat.
set -u
WT=/home/ttuser/.coworker/wt/bzx-triatt-qkv
OUT=$WT/perf/bzx_triatt_qkv/out
PY=/home/ttuser/tt-bio-dev/env/bin/python
BL=/home/ttuser/.coworker/scripts/benchlock.sh
export TT_VISIBLE_DEVICES=0 TT_BIO_LEASE_CARDS=0 TT_BIO_LEASE_HOLDER=worker:bzx-triatt-qkv
cd "$WT" || exit 1
for run in a b; do
  rm -f $OUT/probe_$run.jsonl
  bash "$BL" worker:bzx-triatt-qkv -- timeout 900 "$PY" perf/bzx_triatt_qkv/r4a_probe.py $OUT/probe_$run.jsonl > $OUT/probe_$run.log 2>&1
  echo "[chain1] probe_$run rc=$? $(date -u +%FT%TZ)"
done
echo "[chain1] done $(date -u +%FT%TZ)"
