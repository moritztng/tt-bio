#!/bin/bash
# Wait for run1 then score it. Detached; log $ROW/chain.log
set -u
ROW=/home/ttuser/bzg/bzg-dh2-grade
RUN=$ROW/run1
GPY=/home/ttuser/bzg/bzg-precision-graded/gradeenv/bin/python
cd $ROW/tt-bio || exit 1
for i in $(seq 1 300); do
  [ -s $RUN/STOPPED ] && { echo "$(date -u +%FT%TZ) STOPPED: $(cat $RUN/STOPPED)"; exit 3; }
  n=$(pgrep -cf "spd/bench.py.*$RUN/" || true)
  d=$(ls $RUN/*/c*/done 2>/dev/null | wc -l)
  echo "$(date -u +%FT%TZ) folds=$n done=$d load=$(cut -d' ' -f1 /proc/loadavg)"
  [ "$n" = 0 ] && [ "$d" -ge 2 ] && break
  sleep 60
done
echo "$(date -u +%FT%TZ) scoring"
$GPY perf/spd/grade.py $RUN --base n0 --test d2 --mode normal --data $ROW/spd-data --out $ROW/grade_d2.md > $ROW/grade_d2.log 2>&1
echo "$(date -u +%FT%TZ) grade rc=$? -> $ROW/grade_d2.md"
