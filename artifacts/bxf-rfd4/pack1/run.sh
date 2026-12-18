#!/bin/bash
# bxf-rfd4 pass 1: the packing + heads_on_card A/B on the RFD4 page cell.
# Card 0 on qb2 is this row's grant but another row's chain had it open when this was written,
# so the run starts itself the moment the card goes idle instead of colliding with it.
#   usage: run.sh [card] [wait_seconds] [reps]
set -u
WT=/home/ttuser/.coworker/wt/bxf-rfd4
PY=/home/ttuser/tt-bio-dev/env/bin/python3
CARD=${1:-0}; WAIT=${2:-21600}; REPS=${3:-8}
OUT=$WT/artifacts/bxf-rfd4/pack1
LOG=$OUT/run.log
cd "$WT" || exit 1
mkdir -p "$OUT"
DEADLINE=$(( $(date +%s) + WAIT ))
# Two idle checks 90 s apart, because the chain holding the card now is a loop of arms and the
# seconds between two of its arms are not a free card: taking it there would break its next arm.
idle=0
while [ "$(date +%s)" -lt "$DEADLINE" ]; do
  if fuser "/dev/tenstorrent/$CARD" >/dev/null 2>&1; then idle=0; else idle=$((idle + 1)); fi
  if [ "$idle" -ge 2 ]; then
    echo "=== $(date -u +%FT%TZ) card $CARD idle, starting $REPS reps" >> "$LOG"
    TT_VISIBLE_DEVICES=$CARD TT_BIO_LEASE_CARDS=$CARD TT_BIO_LEASE_HOLDER=worker:bxf-rfd4 \
      timeout 10800 "$PY" perf/bxf/rfd4_pack.py --out "$OUT/result.json" --reps "$REPS" >> "$LOG" 2>&1
    echo "=== rc=$? $(date -u +%FT%TZ) finished" >> "$LOG"
    exit 0
  fi
  sleep 90
done
echo "=== $(date -u +%FT%TZ) card $CARD never went idle inside ${WAIT}s, nothing measured" >> "$LOG"
exit 1
