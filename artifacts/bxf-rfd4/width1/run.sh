#!/bin/bash
# bxf-rfd4 pass 5: is `auto_width` leaving width on the table at 336 tokens?
#
# engine.auto_width prices one design's T1 outputs against the fixed 1 GiB
# `_TRIMUL_INPROJ_FUSED_BYTES` and gets 4 at 336 tokens. The gate T1 itself applies is
# `_t1_cap` = max(1 GiB, DRAM/3) scaled by the shape's recorded budget (`T1_OWN_BUDGET` is True on
# main), which on a Blackhole chip is several GiB. At 352 padded tokens a design costs T1
# 0.207 GiB, so width 8 asks 1.65 GiB and width 16 asks 3.31 GiB, both under that gate.
# RFN measured wider-is-faster up to the T1 bound at this size (352: 4 against 2 = 1.072x).
# Every leg records whether T1 actually kept the fused route (`t1_taken` / `t1_declined` /
# `t1_why`), so a width that fell onto the channel loop cannot read as a slow width.
#   usage: run.sh [card] [reps] [designs]
set -u
WT=/home/ttuser/.coworker/wt/bxf-rfd4
PY=/home/ttuser/tt-bio-dev/env/bin/python3
CARD=${1:-0}; REPS=${2:-4}; DESIGNS=${3:-16}
OUT=$WT/artifacts/bxf-rfd4/width1
LOG=$OUT/run.log
WAITPID=${WAITPID:-0}
cd "$WT" || exit 1
mkdir -p "$OUT"
if [ "$WAITPID" != 0 ]; then
  echo "=== $(date -u +%FT%TZ) waiting for pid $WAITPID (pass 4, the rate cell) to finish" >> "$LOG"
  for _ in $(seq 1 360); do kill -0 "$WAITPID" 2>/dev/null || break; sleep 30; done
fi
echo "=== $(date -u +%FT%TZ) asking for benchlock, card $CARD, $REPS reps, $DESIGNS designs a leg" >> "$LOG"
TT_VISIBLE_DEVICES=$CARD TT_BIO_LEASE_CARDS=$CARD TT_BIO_LEASE_HOLDER=worker:bxf-rfd4 \
  /home/ttuser/.coworker/scripts/benchlock.sh worker:bxf-rfd4 -- \
  timeout 14400 "$PY" perf/bxf/rfd4_pack.py --out "$OUT/result.json" \
    --width-legs auto,8,16 --reps "$REPS" --designs "$DESIGNS" >> "$LOG" 2>&1
echo "=== rc=$? $(date -u +%FT%TZ) finished" >> "$LOG"
