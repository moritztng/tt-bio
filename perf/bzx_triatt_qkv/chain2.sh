#!/bin/bash
# bzx-triatt-qkv chain2 (card 2): R4a op probe at 512, unlocked (benchlock held 2 h+ by a ttdft run),
# arms interleaved ABBA within one process so box load hits every arm alike; AICLK sampled during each arm.
set -u
WT=/home/ttuser/.coworker/wt/bzx-triatt-qkv
OUT=$WT/perf/bzx_triatt_qkv/out
PY=/home/ttuser/tt-bio-dev/env/bin/python
export TT_VISIBLE_DEVICES=2 TT_BIO_LEASE_CARDS=2 TT_BIO_LEASE_HOLDER=worker:bzx-triatt-qkv
cd "$WT" || exit 1
for run in a b; do
  echo "[chain2] probe_$run start load=$(cut -d" " -f1 /proc/loadavg) $(date -u +%FT%TZ)"
  timeout 900 "$PY" perf/bzx_triatt_qkv/r4a_probe.py $OUT/probe_$run.jsonl --reps 12 > $OUT/probe_$run.log 2>&1
  echo "[chain2] probe_$run rc=$? load=$(cut -d" " -f1 /proc/loadavg) $(date -u +%FT%TZ)"
done
echo "[chain2] done $(date -u +%FT%TZ)"
