#!/bin/bash
# D-H2 failed as a pair, so grade its halves: `dit_hifi2` alone and `dit_cond_hifi2` alone, against the SAME
# n0 reps already in run1 (grade.py rglobs run1/<arm>/c<chip>, so no baseline is re-folded).
#
#   nohup bash perf/bzg_dh2/split.sh > /home/ttuser/bzg/bzg-dh2-grade/split.log 2>&1 &
#
# Parks until the B=8 timing legs are done: a 2-chip grade loads the box and would void them.
set -u
ROW=${ROW:-/home/ttuser/bzg/bzg-dh2-grade}
RUN=$ROW/run1
GPY=/home/ttuser/bzg/bzg-precision-graded/gradeenv/bin/python
cd $ROW/tt-bio || exit 1
log() { echo "$(date -u +%FT%TZ) $*"; }

for i in $(seq 1 240); do
  pgrep -f "bzg_dh2/timing.sh" > /dev/null || break
  [ $((i % 10)) = 1 ] && log "timing legs still running, waiting"
  sleep 60
done
log "timing clear, launching split arms"

export ROW TREE=$ROW/tt-bio DATA=$ROW/spd-data RUN CHIPS="11 29"
export ARMS="h2:L=+dit_hifi2 c2:L=+dit_cond_hifi2"
export IN="9TH6,9W89,9W8A,9TY2,9W3L,9LV4,9LLG,28VJ,9HL2,9DBP,9PCQ,l512"
setsid nohup bash perf/bzg_precision/grade_glx.sh > $ROW/run2.log 2>&1 &
log "grade pid $!"
sleep 30

for i in $(seq 1 300); do
  [ -s $RUN/STOPPED ] && { log "STOPPED: $(cat $RUN/STOPPED)"; exit 3; }
  n=$(pgrep -cf "spd/bench.py.*$RUN/" || true)
  [ "${n:-0}" = 0 ] && break
  [ $((i % 10)) = 1 ] && log "folds=$n load=$(cut -d' ' -f1 /proc/loadavg)"
  sleep 60
done

for arm in h2 c2; do
  log "scoring $arm"
  $GPY perf/spd/grade.py $RUN --base n0 --test $arm --mode normal --data $ROW/spd-data \
    --out $ROW/grade_$arm.md > $ROW/grade_$arm.log 2>&1
  log "$arm rc=$? -> $ROW/grade_$arm.md"
done
log "split done"
