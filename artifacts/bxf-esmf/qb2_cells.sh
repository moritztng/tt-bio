#!/bin/bash
# bxf-esmf: quiet benchlocked rate cells on qb2 chip 1, bundled into ONE benchlock acquire.
#   1-4: A-B-B-A IL=16 gather on esmfold2-fast --fast (same chip as rate2 5.2587 s/fold base)
#   5-7: re-take the three cells discarded from rate2 (loadavg 12-15):
#        cell-ff-normal, cell-ef2-fast (with IL=16), cell-ef2-normal.
set -u
WT=/home/ttuser/.coworker/wt/bxf-esmf
PY=/home/ttuser/tt-bio-dev/env/bin/python3
OUT=$WT/artifacts/bxf-esmf/qb2_cells
LOG=$OUT/run.log
CHIPLOCK=/home/ttuser/spd_qb2_chip1.lock
BL=/home/ttuser/.coworker/scripts/benchlock.sh
cd "$WT" || exit 1
mkdir -p "$OUT"
export TT_VISIBLE_DEVICES=1 TT_BIO_LEASE_CARDS=1 TT_BIO_LEASE_HOLDER=worker:bxf-esmf
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export PYTHONPATH="$WT"

run_legs() {
  for spec in \
    "ab-noil16-0:-trimul_t1b8-trimul_t1b8_il16:esmfold2-fast:fast" \
    "ab-il16-0::esmfold2-fast:fast" \
    "ab-il16-1::esmfold2-fast:fast" \
    "ab-noil16-1:-trimul_t1b8-trimul_t1b8_il16:esmfold2-fast:fast" \
    "cell-ff-normal::esmfold2-fast:normal" \
    "cell-ef2-fast::esmfold2:fast" \
    "cell-ef2-normal::esmfold2:normal"; do
    tag=${spec%%:*}; rest=${spec#*:}
    lev=${rest%%:*}; rest=${rest#*:}
    model=${rest%%:*}; mode=${rest#*:}
    if [ -s "$OUT/$tag.json" ] && grep -q "\"summary\"" "$OUT/$tag.json"; then
      echo "=== SKIP complete $tag ===" >> "$LOG"; continue
    fi
    fastflag=""; [ "$mode" = fast ] && fastflag="--fast"
    echo "=== LEG $(date -u +%FT%TZ) $tag model=$model mode=$mode lev=[$lev] load=$(cat /proc/loadavg) ===" >> "$LOG"
    if [ -n "$lev" ]; then
      TT_BIO_LEVERS="$lev" flock "$CHIPLOCK" timeout 1200 "$PY" perf/bxf_esmf/rate.py \
        --model "$model" $fastflag --duration-s 120 --warmup 2 \
        --label "$tag" --out "$OUT/$tag.json" >> "$LOG" 2>&1
    else
      env -u TT_BIO_LEVERS flock "$CHIPLOCK" timeout 1200 "$PY" perf/bxf_esmf/rate.py \
        --model "$model" $fastflag --duration-s 120 --warmup 2 \
        --label "$tag" --out "$OUT/$tag.json" >> "$LOG" 2>&1
    fi
    echo "=== LEG rc=$? $(date -u +%FT%TZ) $tag ===" >> "$LOG"
  done
}
echo "=== qb2_cells start $(date -u +%FT%TZ) pid=$$ git $(git rev-parse --short HEAD) ===" >> "$LOG"
BENCHLOCK_WAIT_S=14400 "$BL" worker:bxf-esmf -- bash -c "$(declare -f run_legs); OUT=$OUT LOG=$LOG CHIPLOCK=$CHIPLOCK PY=$PY run_legs" >> "$LOG" 2>&1
echo "=== qb2_cells done rc=$? $(date -u +%FT%TZ) ===" >> "$LOG"
