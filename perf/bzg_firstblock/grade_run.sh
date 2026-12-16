#!/bin/bash
# The release accuracy gate for the seeded-featurisation fix, on this row's four chips (24-27) of .33.
# Three phases, each phase waiting for the one before it, so no chip ever runs two legs at once:
#   1. the paired arms, main (as shipped) and the fix, both serial, two shards each over the four chips;
#   2. the fix at width 8, the thing the fix exists to make reproducible, over the same four chips;
#   3. reproducibility: all 11 complexes at seed 101, as two fresh processes on two chips that did NOT
#      fold them in phase 1, so a digest comparison spans three processes and three cards.
# Phases 4-6 repeat the fix with per-row sampler draws (--row-draws), so a fold sees the same noise at width 1
# and width 8 and the B=8 pose deviation measures the batch, not a re-seed of rows 1-7:
#   4. fixb1r, the fix serial, four shards;  5. fixb8r, the fix at width 8;
#   6. repro8, width 8 again with every complex on a different chip than in phase 5 (the first-block defect).
# Phase 7 repeats that cross-chip width-8 check on the production path (no --row-draws), so the
# reproducibility claim covers what actually serves, not just the grading hook.
# PHASES="4 5 6" runs only those (default "1 2 3").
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
PHASES=${PHASES:-1 2 3}
on() { case " $PHASES " in *" $1 "*) return 0;; esac; return 1; }
HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$RUN"
log() { echo "$(date -u +%FT%TZ) $*"; }

# One leg: arm, chip, inputs, width, seed order, tree, seeds, out subdir. Retries three times; a leg that
# already wrote `done` is skipped, so a relaunch after a restart resumes instead of re-folding.
leg() {
  local arm=$1 chip=$2 ins=$3 width=$4 order=$5 tree=$6 seeds=$7 sub=$8 extra=${9:-}
  local out=$RUN/$sub/c$chip
  [ -s "$out/done" ] && { log "skip $sub c$chip: done"; return 0; }
  mkdir -p "$out"
  for try in 1 2 3; do
    [ -s "$RUN/STOPPED" ] && { log "STOPPED, not launching $sub c$chip"; return 3; }
    ROW=$ROW TREE=$tree CHIP=$chip timeout 25200 bash "$HERE/chip_run.sh" perf/bzg_firstblock/grade_fb.py \
        --arm "$arm" --chip "$chip" --inputs "$ins" --width "$width" --seed-order "$order" \
        --seeds "$seeds" $extra --data "$DATA" --out "$out" >> "$out/run.log.$try" 2>&1 \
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

on 1 && { log "phase 1: paired serial arms"
leg mainb1 24 "$SA" 1 pre  "$ROW/tree-main" "$SEEDS" mainb1 &
leg mainb1 25 "$SB" 1 pre  "$ROW/tree-main" "$SEEDS" mainb1 &
leg fixb1  26 "$SA" 1 post "$ROW/tree-fix"  "$SEEDS" fixb1 &
leg fixb1  27 "$SB" 1 post "$ROW/tree-fix"  "$SEEDS" fixb1 &
wait
log "phase 1 done"; }

on 2 && { log "phase 2: the fix at width 8"
leg fixb8 24 9DBP,28VJ,9TY2 8 post "$ROW/tree-fix" "$SEEDS" fixb8 &
leg fixb8 25 9W8A,9HL2      8 post "$ROW/tree-fix" "$SEEDS" fixb8 &
leg fixb8 26 9W89,9LV4,9W3L 8 post "$ROW/tree-fix" "$SEEDS" fixb8 &
leg fixb8 27 9TH6,9PCQ,9LLG 8 post "$ROW/tree-fix" "$SEEDS" fixb8 &
wait
log "phase 2 done"; }

on 3 && { log "phase 3: cross-chip reproducibility, all 11 at seed 101"
leg fixb1 24 "$ALL" 1 post "$ROW/tree-fix" 101 repro_a &
leg fixb1 25 "$ALL" 1 post "$ROW/tree-fix" 101 repro_b &
wait
log "phase 3 done"; }

F="$ROW/tree-fix"
on 4 && { log "phase 4: the fix serial, per-row draws"
leg fixb1r 24 9DBP,28VJ,9TY2 1 post "$F" "$SEEDS" fixb1r --row-draws &
leg fixb1r 25 9W8A,9HL2      1 post "$F" "$SEEDS" fixb1r --row-draws &
leg fixb1r 26 9W89,9LV4,9W3L 1 post "$F" "$SEEDS" fixb1r --row-draws &
leg fixb1r 27 9TH6,9PCQ,9LLG 1 post "$F" "$SEEDS" fixb1r --row-draws &
wait; log "phase 4 done"; }
on 5 && { log "phase 5: the fix at width 8, per-row draws"
leg fixb8r 24 9DBP,28VJ,9TY2 8 post "$F" "$SEEDS" fixb8r --row-draws &
leg fixb8r 25 9W8A,9HL2      8 post "$F" "$SEEDS" fixb8r --row-draws &
leg fixb8r 26 9W89,9LV4,9W3L 8 post "$F" "$SEEDS" fixb8r --row-draws &
leg fixb8r 27 9TH6,9PCQ,9LLG 8 post "$F" "$SEEDS" fixb8r --row-draws &
wait; log "phase 5 done"; }
on 6 && { log "phase 6: width-8 reproducibility, every complex on another chip"
leg fixb8r 24 9TH6,9PCQ,9LLG 8 post "$F" "$SEEDS" repro8 --row-draws &
leg fixb8r 25 9DBP,28VJ,9TY2 8 post "$F" "$SEEDS" repro8 --row-draws &
leg fixb8r 26 9W8A,9HL2      8 post "$F" "$SEEDS" repro8 --row-draws &
leg fixb8r 27 9W89,9LV4,9W3L 8 post "$F" "$SEEDS" repro8 --row-draws &
wait; log "phase 6 done"; }
on 7 && { log "phase 7: width-8 reproducibility on the PRODUCTION path (no --row-draws), chips swapped vs phase 2"
leg fixb8 24 9TH6,9PCQ,9LLG 8 post "$F" "$SEEDS" repro8p &
leg fixb8 25 9DBP,28VJ,9TY2 8 post "$F" "$SEEDS" repro8p &
leg fixb8 26 9W8A,9HL2      8 post "$F" "$SEEDS" repro8p &
leg fixb8 27 9W89,9LV4,9W3L 8 post "$F" "$SEEDS" repro8p &
wait; log "phase 7 done"; }
log "phases $PHASES finished"
