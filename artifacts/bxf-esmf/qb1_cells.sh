#!/bin/bash
# bxf-esmf: the three non-bar rate cells on qb1 card 1 (p150a, unlocked, quiet box).
#   cell-ff-normal   esmfold2-fast normal
#   cell-ef2-fast    esmfold2      --fast
#   cell-ef2-normal  esmfold2      normal
# These three were discarded from the 09:4xZ qb2 lock (loadavg 12-15) and are queued again on qb2,
# but qb2 is at loadavg 40+ under another row's host grade, so take them here as well: qb1 p150a is
# the box the campaign's "today" cells came from, and it is at loadavg ~4. Unlocked per the
# orchestrator's qb1 rule; loadavg and AICLK are recorded per leg and per fold.
set -u
WT=/home/ttuser/.coworker/wt/bxf-esmf
PY=/home/ttuser/tt-bio-dev/env/bin/python3
OUT=$WT/artifacts/bxf-esmf/qb1_cells
LOG=$OUT/run.log
cd "$WT" || exit 1
mkdir -p "$OUT"
export TT_VISIBLE_DEVICES=1 TT_BIO_LEASE_CARDS=1 TT_BIO_LEASE_HOLDER=worker:bxf-esmf
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export PYTHONPATH="$WT"

echo "=== qb1_cells start $(date -u +%FT%TZ) pid=$$ git $(git rev-parse --short HEAD) load=$(cat /proc/loadavg) ===" >> "$LOG"
for spec in "cell-ff-normal:esmfold2-fast:normal" \
            "cell-ef2-fast:esmfold2:fast" \
            "cell-ef2-normal:esmfold2:normal"; do
  tag=${spec%%:*}; rest=${spec#*:}
  model=${rest%%:*}; mode=${rest#*:}
  if [ -s "$OUT/$tag.json" ] && grep -q "\"summary\"" "$OUT/$tag.json"; then
    echo "=== SKIP complete $tag ===" >> "$LOG"; continue
  fi
  fastflag=""; [ "$mode" = fast ] && fastflag="--fast"
  echo "=== LEG $(date -u +%FT%TZ) $tag model=$model mode=$mode load=$(cat /proc/loadavg) ===" >> "$LOG"
  env -u TT_BIO_LEVERS timeout 1500 "$PY" perf/bxf_esmf/rate.py --model "$model" $fastflag \
    --duration-s 120 --warmup 2 --label "$tag" --out "$OUT/$tag.json" >> "$LOG" 2>&1
  echo "=== LEG rc=$? $(date -u +%FT%TZ) $tag ===" >> "$LOG"
done
echo "=== qb1_cells done $(date -u +%FT%TZ) ===" >> "$LOG"
