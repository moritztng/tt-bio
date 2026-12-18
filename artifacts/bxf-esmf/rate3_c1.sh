#!/bin/bash
# bxf-esmf: p150a A-B-B-A rate delta for the IL=16 bfp8 T1 gather on qb1 card 1 (unlocked).
#   A = pre-IL=16 shipping Blackhole fast set (-trimul_t1b8-trimul_t1b8_il16)
#   B = shipping Blackhole fast set with IL=16 gather (main ad4f7aa30 / branch HEAD)
# Runs unlocked per orchestrator rule (qb1 has permanent foreign folds outside benchlock;
# A-B-B-A cancels co-tenant drift; loadavg and AICLK are recorded per fold).
set -u
WT=/home/ttuser/.coworker/wt/bxf-esmf
PY=/home/ttuser/tt-bio-dev/env/bin/python3
OUT=$WT/artifacts/bxf-esmf/rate3_c1
LOG=$OUT/run.log
cd "$WT" || exit 1
mkdir -p "$OUT"
export TT_VISIBLE_DEVICES=1 TT_BIO_LEASE_CARDS=1 TT_BIO_LEASE_HOLDER=worker:bxf-esmf
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export PYTHONPATH="$WT"

echo "=== rate3_c1 start $(date -u +%FT%TZ) pid=$$ git $(git rev-parse --short HEAD) load=$(cat /proc/loadavg) ===" >> "$LOG"
for spec in "ab-noil16-0:-trimul_t1b8-trimul_t1b8_il16" "ab-il16-0:" \
            "ab-il16-1:" "ab-noil16-1:-trimul_t1b8-trimul_t1b8_il16"; do
  tag=${spec%%:*}; lev=${spec#*:}
  if [ -s "$OUT/$tag.json" ] && grep -q "\"summary\"" "$OUT/$tag.json"; then
    echo "=== SKIP complete $tag ===" >> "$LOG"; continue
  fi
  echo "=== LEG $(date -u +%FT%TZ) $tag lev=[$lev] load=$(cat /proc/loadavg) ===" >> "$LOG"
  if [ -n "$lev" ]; then
    TT_BIO_LEVERS="$lev" timeout 1500 "$PY" perf/bxf_esmf/rate.py --model esmfold2-fast --fast \
      --duration-s 120 --warmup 2 --label "$tag" --out "$OUT/$tag.json" >> "$LOG" 2>&1
  else
    env -u TT_BIO_LEVERS timeout 1500 "$PY" perf/bxf_esmf/rate.py --model esmfold2-fast --fast \
      --duration-s 120 --warmup 2 --label "$tag" --out "$OUT/$tag.json" >> "$LOG" 2>&1
  fi
  echo "=== LEG rc=$? $(date -u +%FT%TZ) $tag ===" >> "$LOG"
done
echo "=== rate3_c1 done $(date -u +%FT%TZ) ===" >> "$LOG"
