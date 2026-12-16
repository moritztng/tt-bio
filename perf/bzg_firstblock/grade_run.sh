#!/bin/bash
# The release accuracy gate for the seeded-featurisation fix, on this row's four chips (24-27) of .33.
# Three phases, each phase waiting for the one before it, so no chip ever runs two legs at once:
#   1. the paired arms, main (as shipped) and the fix, both serial, two shards each over the four chips;
#   2. the fix at width 8, the thing the fix exists to make reproducible, over the same four chips;
#   3. reproducibility: all 11 complexes at seed 101, as two fresh processes on two chips that did NOT
#      fold them in phase 1, so a digest comparison spans three processes and three cards.
#
#   ROW=/home/ttuser/bzg/bzg-firstblock-grade RUN=$ROW/run1 nohup setsid bash perf/bzg_firstblock/grade_run.sh \
#       > $ROW/run1.log 2>&1 &
set -u
ROW=${ROW:-/home/ttuser/bzg/bzg-firstblock-grade}
RUN=${RUN:-$ROW/run1}
DATA=${DATA:-$ROW/spd-data}
SEEDS=${SEEDS:-101-108}
# Longest first into two bins by tokens^2: 9DBP 791, 9W8A 778, 9W89 772, 9TH6 679, 9PCQ 678, 9LLG 611,
# 28VJ 559, 9LV4 555, 9HL2 552, 9W3L 546, 9TY2 515.
SA=${SA:-9DBP,9W89,9PCQ,28VJ,9HL2,9TY2}
SB=${SB:-9W8A,9TH6,9LLG,9LV4,9W3L}
ALL=${ALL:-9DBP,9W8A,9W89,9TH6,9PCQ,9LLG,28VJ,9LV4,9HL2,9W3L,9TY2}
HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$RUN"
log() { echo "$(date -u +%FT%TZ) $*"; }

# One leg: arm, chip, inputs, width, seed order, tree, seeds, out subdir. Retries three times; a leg that
# already wrote `done` is skipped, so a relaunch after a restart resumes instead of re-folding.
leg() {
  local arm=$1 chip=$2 ins=$3 width=$4 order=$5 tree=$6 seeds=$7 sub=$8
  local out=$RUN/$sub/c$chip
  [ -s "$out/done" ] && { log "skip $sub c$chip: done"; return 0; }
  mkdir -p "$out"
  for try in 1 2 3; do
    [ -s "$RUN/STOPPED" ] && { log "STOPPED, not launching $sub c$chip"; return 3; }
    ROW=$ROW TREE=$tree CHIP=$chip timeout 25200 bash "$HERE/chip_run.sh" perf/bzg_firstblock/grade_fb.py \
        --arm "$arm" --chip "$chip" --inputs "$ins" --width "$width" --seed-order "$order" \
        --seeds "$seeds" --data "$DATA" --out "$out" >> "$out/run.log.$try" 2>&1 \
      && { date -u +%FT%TZ > "$out/done"; log "end $sub c$chip ok"; return 0; }
    log "retry $sub c$chip after attempt $try"
    sleep $((30 * try))
  done
  log "FAILED $sub c$chip"
  return 1
}

RUN=$RUN PAT="grade_fb.py.*--out $RUN/" EVERY=120 nohup bash "$HERE/../bzg_precision/pod_watch.sh" \
    >> "$RUN/watch.log" 2>&1 &
log "pod watch pid $!"

log "phase 1: paired serial arms"
leg mainb1 24 "$SA" 1 pre  "$ROW/tree-main" "$SEEDS" mainb1 &
leg mainb1 25 "$SB" 1 pre  "$ROW/tree-main" "$SEEDS" mainb1 &
leg fixb1  26 "$SA" 1 post "$ROW/tree-fix"  "$SEEDS" fixb1 &
leg fixb1  27 "$SB" 1 post "$ROW/tree-fix"  "$SEEDS" fixb1 &
wait
log "phase 1 done"

log "phase 2: the fix at width 8"
leg fixb8 24 9DBP,28VJ,9TY2 8 post "$ROW/tree-fix" "$SEEDS" fixb8 &
leg fixb8 25 9W8A,9HL2      8 post "$ROW/tree-fix" "$SEEDS" fixb8 &
leg fixb8 26 9W89,9LV4,9W3L 8 post "$ROW/tree-fix" "$SEEDS" fixb8 &
leg fixb8 27 9TH6,9PCQ,9LLG 8 post "$ROW/tree-fix" "$SEEDS" fixb8 &
wait
log "phase 2 done"

log "phase 3: cross-chip reproducibility, all 11 at seed 101"
leg fixb1 24 "$ALL" 1 post "$ROW/tree-fix" 101 repro_a &
leg fixb1 25 "$ALL" 1 post "$ROW/tree-fix" 101 repro_b &
wait
log "phase 3 done; all phases finished"
