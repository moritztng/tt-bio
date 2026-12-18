#!/bin/bash
# bxf-rfd4 pass 4: the RATE cell. The page cell and pass 2 both ran designs one trunk batch at a
# time, so the engine's lane driver (sampler.run_lanes, which runs one lane's host work while
# another lane's trunk call is on the card) never ran. This asks ONE design() call for 8 and for
# 16 designs at 336 tokens, where auto_width is 4, so the engine splits them into 2 and 4 lanes.
# b16 is the fleet's own job cap at this size (job_batch(336)[1]).
# All four legs in one process, order reversed on odd reps, under benchlock with the in-fold AICLK.
#   usage: run.sh [card] [reps] [designs]
set -u
WT=/home/ttuser/.coworker/wt/bxf-rfd4
PY=/home/ttuser/tt-bio-dev/env/bin/python3
CARD=${1:-0}; REPS=${2:-4}; DESIGNS=${3:-16}
OUT=$WT/artifacts/bxf-rfd4/rate1
LOG=$OUT/run.log
cd "$WT" || exit 1
mkdir -p "$OUT"
echo "=== $(date -u +%FT%TZ) asking for benchlock, card $CARD, $REPS reps, $DESIGNS designs a leg" >> "$LOG"
TT_VISIBLE_DEVICES=$CARD TT_BIO_LEASE_CARDS=$CARD TT_BIO_LEASE_HOLDER=worker:bxf-rfd4 \
  /home/ttuser/.coworker/scripts/benchlock.sh worker:bxf-rfd4 -- \
  timeout 14400 "$PY" perf/bxf/rfd4_pack.py --out "$OUT/result.json" \
    --legs page,b4,b8,b16 --reps "$REPS" --designs "$DESIGNS" >> "$LOG" 2>&1
echo "=== rc=$? $(date -u +%FT%TZ) finished" >> "$LOG"
