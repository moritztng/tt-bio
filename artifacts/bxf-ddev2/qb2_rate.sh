#!/bin/bash
# bxf-ddev2: OpenDDE v2 cross-fold rate cells on qb2 card 1, ONE benchlock acquire.
# Widths 1, 4, 8 through worker.predict_many with the device-resident diffusion rollout
# (f15d8dd41) and the rollout firing counter (eea8e4cb9). Overlap arm off: it read null
# twice on .33 (42.232 vs 42.148 at B=1, 41.931 vs 42.031 at B=2).
set -u
WT=/home/ttuser/.coworker/wt/bxf-ddev2
PY=/home/ttuser/tt-bio-dev/env/bin/python3
OUT=$WT/artifacts/bxf-ddev2/qb2rate
LOG=$OUT/run.log
CHIPLOCK=/home/ttuser/spd_qb2_chip1.lock
BL=/home/ttuser/.coworker/scripts/benchlock.sh
cd "$WT" || exit 1
mkdir -p "$OUT"
export TT_VISIBLE_DEVICES=1 TT_BIO_LEASE_CARDS=1 TT_BIO_LEASE_HOLDER=worker:bxf-ddev2
export TT_BIO_OPENDDE_V2=/home/ttuser/conf/kestrel/drop/opendde_v2_rc_bf16.pt
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
export PYTHONPATH="$WT"

run_legs() {
  echo "=== ACQUIRED $(date -u +%FT%TZ) load=$(cat /proc/loadavg) ===" >> "$LOG"
  for B in 1 4 8; do
    tag=w$B
    if [ -s "$OUT/$tag.json" ] && grep -q '"ok": true' "$OUT/$tag.json"; then
      echo "=== SKIP complete $tag ===" >> "$LOG"; continue
    fi
    echo "=== LEG $(date -u +%FT%TZ) width=$B load=$(cat /proc/loadavg) ===" >> "$LOG"
    flock "$CHIPLOCK" timeout 2400 "$PY" perf/bxf_ddev2/batch_check.py \
      --mode sweep --widths "$B" --repeat 2 --overlap-batches 0 \
      --out "$OUT/$tag.json" >> "$LOG" 2>&1
    echo "=== LEG $tag rc=$? $(date -u +%FT%TZ) ===" >> "$LOG"
  done
  echo "=== ALL LEGS DONE $(date -u +%FT%TZ) ===" >> "$LOG"
}
export -f run_legs
export WT PY OUT LOG CHIPLOCK

echo "=== WAITING FOR BENCHLOCK $(date -u +%FT%TZ) load=$(cat /proc/loadavg) ===" >> "$LOG"
BENCHLOCK_WAIT_S=5400 BENCHLOCK_LOAD_WAIT_S=1800 "$BL" bxf-ddev2-qb2rate -- \
  bash -c run_legs >> "$LOG" 2>&1
echo "=== BENCHLOCK EXIT rc=$? $(date -u +%FT%TZ) ===" >> "$LOG"
