#!/bin/bash
# bxf-esmf: p150a A-B-B-A rate delta for the device-untilized confidence-head reads (lever ef2_conf_rm) on qb1 card 1.
#   A = shipping Blackhole fast set (branch HEAD)
#   B = the same plus +ef2_conf_rm (same values by construction: the digests must match)
# Runs unlocked per orchestrator rule (qb1 has permanent foreign folds outside benchlock;
# A-B-B-A cancels co-tenant drift; loadavg and AICLK are recorded per fold).
set -u
WT=/home/ttuser/.coworker/wt/bxf-esmf
PY=/home/ttuser/tt-bio-dev/env/bin/python3
OUT=$WT/artifacts/bxf-esmf/confrm_ab
LOG=$OUT/run.log
cd "$WT" || exit 1
mkdir -p "$OUT"
export TT_VISIBLE_DEVICES=1 TT_BIO_LEASE_CARDS=1 TT_BIO_LEASE_HOLDER=worker:bxf-esmf
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export PYTHONPATH="$WT"

echo "=== confrm_ab start $(date -u +%FT%TZ) pid=$$ git $(git rev-parse --short HEAD) load=$(cat /proc/loadavg) ===" >> "$LOG"
for spec in "cr-base-0:" "cr-on-0:+ef2_conf_rm" \
            "cr-on-1:+ef2_conf_rm" "cr-base-1:"; do
  tag=${spec%%:*}; lev=${spec#*:}
  if [ -s "$OUT/$tag.json" ] && grep -q "\"summary\"" "$OUT/$tag.json"; then
    echo "=== SKIP complete $tag ===" >> "$LOG"; continue
  fi
  echo "=== LEG $(date -u +%FT%TZ) $tag lev=[$lev] load=$(cat /proc/loadavg) ===" >> "$LOG"
  if [ -n "$lev" ]; then
    TT_BIO_LEVERS="$lev" flock -w 1800 /home/ttuser/spd_qb1_card1.lock timeout 1500 "$PY" perf/bxf_esmf/rate.py --model esmfold2-fast --fast \
      --duration-s 120 --warmup 2 --label "$tag" --out "$OUT/$tag.json" >> "$LOG" 2>&1
  else
    env -u TT_BIO_LEVERS flock -w 1800 /home/ttuser/spd_qb1_card1.lock timeout 1500 "$PY" perf/bxf_esmf/rate.py --model esmfold2-fast --fast \
      --duration-s 120 --warmup 2 --label "$tag" --out "$OUT/$tag.json" >> "$LOG" 2>&1
  fi
  echo "=== LEG rc=$? $(date -u +%FT%TZ) $tag ===" >> "$LOG"
done
echo "=== confrm_ab done $(date -u +%FT%TZ) ===" >> "$LOG"
