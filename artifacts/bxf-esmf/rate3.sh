#!/bin/bash
# bxf-esmf: does the IL=16 bfp8 T1 gather pay? A-B-B-A rate cell on qb1 card 3, one benchlock acquire.
#   A = the shipping Blackhole fast set WITHOUT the gather (-trimul_t1b8-trimul_t1b8_il16)
#   B = branch HEAD's set, which carries it (51196dab6)
# Both sets are graded; this decides whether the second it screened at (-0.169 s, inside drift) is real.
set -u
WT=/home/ttuser/.coworker/wt/bxf-esmf
PY=/home/ttuser/tt-bio-dev/env/bin/python3
OUT=$WT/artifacts/bxf-esmf/rate3
LOG=$OUT/run.log
BL=/home/ttuser/.coworker/scripts/benchlock.sh
cd "$WT" || exit 1
mkdir -p "$OUT"
export TT_VISIBLE_DEVICES=3 TT_BIO_LEASE_CARDS=3 TT_BIO_LEASE_HOLDER=worker:bxf-esmf
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export PYTHONPATH="$WT"

run_legs() {
  for spec in "ab-noil16-0:-trimul_t1b8-trimul_t1b8_il16" "ab-il16-0:" \
              "ab-il16-1:" "ab-noil16-1:-trimul_t1b8-trimul_t1b8_il16"; do
    tag=${spec%%:*}; lev=${spec#*:}
    [ -f "$OUT/$tag.json" ] && { echo "=== SKIP $tag ===" >> "$LOG"; continue; }
    echo "=== LEG $(date -u +%FT%TZ) $tag lev=[$lev] ===" >> "$LOG"
    TT_BIO_LEVERS="$lev" timeout 1500 "$PY" perf/bxf_esmf/rate.py --model esmfold2-fast --fast \
      --duration-s 120 --warmup 2 --label "$tag" --out "$OUT/$tag.json" >> "$LOG" 2>&1
    echo "=== LEG rc=$? $(date -u +%FT%TZ) $tag ===" >> "$LOG"
  done
}
echo "=== rate3 start $(date -u +%FT%TZ) pid=$$ git $(git rev-parse --short HEAD) ===" >> "$LOG"
BENCHLOCK_WAIT_S=10800 "$BL" worker:bxf-esmf -- bash -c "$(declare -f run_legs); OUT=$OUT LOG=$LOG PY=$PY run_legs" >> "$LOG" 2>&1
echo "=== rate3 done rc=$? $(date -u +%FT%TZ) ===" >> "$LOG"
