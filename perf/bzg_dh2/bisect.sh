#!/bin/bash
# The cs stack (dit_cond_hifi2 + dit_cond_grid) failed on irmsd, so grade its halves against the SAME fresh n0
# reps already in run3 (main 163e45960): g1 = +dit_cond_grid alone, c3 = +dit_cond_hifi2 alone on this tree.
#
#   nohup bash perf/bzg_dh2/bisect.sh > /home/ttuser/bzg/bzg-dh2-grade/bisect.log 2>&1 &
set -u
ROW=${ROW:-/home/ttuser/bzg/bzg-dh2-grade}
RUN=$ROW/run3
GPY=/home/ttuser/bzg/bzg-precision-graded/gradeenv/bin/python
cd $ROW/tt-bio || exit 1
log() { echo "$(date -u +%FT%TZ) $*"; }

export ROW TREE=$ROW/tt-bio DATA=$ROW/spd-data RUN CHIPS="11 16 17 18 19 28"
export ARMS="g1:L=+dit_cond_grid c3:L=+dit_cond_hifi2"
export IN="9TH6,9W89,9W8A,9TY2,9W3L,9LV4,9LLG,28VJ,9HL2,9DBP,9PCQ,l512"
setsid nohup bash perf/bzg_precision/grade_glx.sh > $ROW/run4.log 2>&1 &
log "grade pid $!"
sleep 30

for i in $(seq 1 300); do
  [ -s $RUN/STOPPED ] && { log "STOPPED: $(cat $RUN/STOPPED)"; exit 3; }
  n=$(pgrep -cf "spd/bench.py.*$RUN/" || true)
  [ "${n:-0}" = 0 ] && break
  [ $((i % 10)) = 1 ] && log "folds=$n load=$(cut -d' ' -f1 /proc/loadavg)"
  sleep 60
done

for arm in g1 c3; do
  log "scoring $arm"
  $GPY perf/spd/grade.py $RUN --base n0 --test $arm --mode normal --data $ROW/spd-data \
    --out $ROW/grade_$arm.md > $ROW/grade_$arm.log 2>&1
  log "$arm rc=$? -> $ROW/grade_$arm.md"
done
log "bisect done"
