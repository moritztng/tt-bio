#!/bin/bash
# bxf-esmf: the owed `rate` baseline first (orchestrator note of 2026-12-18T04:5xZ), then the
# remaining s2 lever arms (screen_bh_s2.sh skips every arm that already has a result.json).
#
# Every timed leg goes through benchlock.sh, so the number is not a co-tenanted one, and through
# the chip-1 flock, so no other arm of this row shares the card.
set -u
WT=/home/ttuser/.coworker/wt/bxf-esmf
PY=/home/ttuser/tt-bio-dev/env/bin/python3
OUT=$WT/artifacts/bxf-esmf/rate
LOG=$OUT/run.log
CHIPLOCK=/home/ttuser/spd_qb2_chip1.lock
BL=/home/ttuser/.coworker/scripts/benchlock.sh
cd "$WT" || exit 1
mkdir -p "$OUT"

export TT_VISIBLE_DEVICES=1 TT_BIO_LEASE_CARDS=1 TT_BIO_LEASE_HOLDER=worker:bxf-esmf
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4

echo "=== rate_then_s2 start $(date -u +%FT%TZ) pid=$$ ===" >> "$LOG"

# 1) Stop the s2 arm loop (the in-flight python arm finishes on its own and frees the chip lock).
if [ -f "$WT/artifacts/bxf-esmf/s2/runner.pid" ]; then
  S2=$(cat "$WT/artifacts/bxf-esmf/s2/runner.pid")
  if kill -0 "$S2" 2>/dev/null; then
    kill "$S2" 2>/dev/null && echo "stopped s2 loop pid=$S2 $(date -u +%FT%TZ)" >> "$LOG"
  fi
fi

# 2) rate cell, both models x both modes, 240 s steady each, under benchlock + chip lock.
for spec in "esmfold2-fast:normal" "esmfold2-fast:fast" "esmfold2:normal" "esmfold2:fast"; do
  model=${spec%:*}; mode=${spec##*:}
  tag="$model-$mode"
  fastflag=""; [ "$mode" = fast ] && fastflag="--fast"
  if [ -f "$OUT/$tag.json" ] && grep -q '"summary"' "$OUT/$tag.json" 2>/dev/null; then
    echo "=== SKIP existing $tag ===" >> "$LOG"; continue
  fi
  echo "=== RATE $(date -u +%FT%TZ) $tag ===" >> "$LOG"
  BENCHLOCK_WAIT_S=3600 "$BL" worker:bxf-esmf -- \
    flock "$CHIPLOCK" timeout 1800 "$PY" perf/bxf_esmf/rate.py \
      --model "$model" $fastflag --duration-s 240 --warmup 2 \
      --label "$tag" --out "$OUT/$tag.json" >> "$LOG" 2>&1
  echo "=== RATE rc=$? $(date -u +%FT%TZ) $tag ===" >> "$LOG"
done

echo "=== rate legs done $(date -u +%FT%TZ) ===" >> "$LOG"

# 3) Finish the remaining s2 lever arms (resumable: existing result.json arms are skipped).
nohup bash "$WT/perf/bxf_esmf/screen_bh_s2.sh" >> "$LOG" 2>&1 &
echo "relaunched s2 pid=$! $(date -u +%FT%TZ)" >> "$LOG"
