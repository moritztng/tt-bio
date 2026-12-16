#!/bin/bash
# wait for run1 (both arms) then score kc vs n0 on the normal gate
set -u
R=/home/ttuser/bzg/bzg-stack-grade; RUN=$R/run1
GPY=/home/ttuser/bzg/bzg-precision-graded/gradeenv/bin/python
cd $R/base || exit 1
for i in $(seq 1 600); do
  [ -s $RUN/STOPPED ] && { echo "$(date -u +%FT%TZ) STOPPED: $(cat $RUN/STOPPED)"; exit 3; }
  n=$(pgrep -cf "spd/bench.py.*$RUN/" || true); d=$(ls $RUN/*/c*/done 2>/dev/null | wc -l)
  echo "$(date -u +%FT%TZ) folds=$n done=$d load=$(cut -d" " -f1 /proc/loadavg)"
  [ "$n" = 0 ] && [ "$d" -ge 2 ] && break
  sleep 60
done
$GPY perf/spd/grade.py $RUN --base n0 --test kc --mode normal --data $R/spd-data --out $R/grade_kc.md > $R/grade_kc.log 2>&1
echo "$(date -u +%FT%TZ) grade rc=$? -> $R/grade_kc.md"
