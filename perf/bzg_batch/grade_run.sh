#!/bin/bash
# The paired B=1 vs B=8 grade on the 11-complex ground-truth set, fanned over this row's eight chips on .33.
# Arm b1 takes the first half of CHIPS, arm b8 the second; each arm's inputs are dealt longest first, so both
# arms fold the same complexes at the same seeds. perf/spd/grade.py then grades the pair:
#
#   ROW=/home/ttuser/bzg/bzg-batch-grade RUN=$ROW/run1 nohup bash perf/bzg_batch/grade_run.sh > $ROW/run1.log 2>&1 &
#   grade.py $RUN --base b1 --test b8 --mode normal --data $ROW/spd-data
set -u
ROW=${ROW:-/home/ttuser/bzg/bzg-batch-grade}
TREE=${TREE:-$ROW/tt-bio}
RUN=${RUN:-$ROW/run1}
DATA=${DATA:-$ROW/spd-data}
SEEDS=${SEEDS:-101-108}
CHIPS=(${CHIPS:-24 25 26 27 28 29 30 31})
ARMS=(${ARMS:-b1 b8})
# Longest first into four bins by tokens^2 (pair work grows ~N^2): 9DBP 791, 9W8A 778, 9W89 772, 9TH6 679,
# 9PCQ 678, 9LLG 611, 28VJ 559, 9LV4 555, 9HL2 552, 9W3L 546, 9TY2 515.
SHARDS=(${SHARDS:-9DBP,9LV4,9TY2 9W8A,28VJ,9HL2 9W89,9LLG 9TH6,9PCQ,9W3L})
HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$RUN"
per=$(( ${#CHIPS[@]} / ${#ARMS[@]} ))
log() { echo "$(date -u +%FT%TZ) $*"; }

for i in "${!ARMS[@]}"; do
  arm=${ARMS[$i]}
  for k in $(seq 0 $((per - 1))); do
    chip=${CHIPS[$((i * per + k))]}; ins=${SHARDS[$k]}; out=$RUN/$arm/c$chip
    [ -n "$ins" ] || continue
    pgrep -f "grade_batch.py .*--out $out\b" > /dev/null && { log "skip $arm c$chip: running"; continue; }
    mkdir -p "$out"
    ( for try in 1 2 3; do
        ROW=$ROW TREE=$TREE CHIP=$chip timeout 21600 bash "$HERE/chip_run.sh" perf/bzg_batch/grade_batch.py \
            --arm "$arm" --chip "$chip" --inputs "$ins" --seeds "$SEEDS" --data "$DATA" --out "$out" \
            >> "$out/run.log.$try" 2>&1 && { date -u +%FT%TZ > "$out/done"; break; }
        log "retry $arm c$chip after attempt $try"
        sleep $((30 * try))
      done; log "end $arm c$chip done=$([ -s $out/done ] && echo 1 || echo 0)" ) &
    log "start $arm c$chip inputs $ins pid $!"
  done
done
RUN=$RUN PAT="grade_batch.py.*--out $RUN/" EVERY=120 nohup bash "$HERE/../bzg_precision/pod_watch.sh" >> "$RUN/watch.log" 2>&1 &
log "pod watch pid $!"
wait
log "all shards finished"
