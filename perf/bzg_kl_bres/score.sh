#!/bin/bash
# Score the bzg-kl-bres grade (n0 vs bres2, 11-set and cropped 512 set) once run.sh writes ALL_DONE.
set -u
R=/home/ttuser/bzg/bzg-kl-bres
RUN=$R/out
PY=/home/ttuser/bzg/bzg-precision-graded/gradeenv/bin/python
while [ ! -e "$RUN/ALL_DONE" ] && [ ! -e "$RUN/STOPPED" ]; do sleep 120; done
[ -e "$RUN/STOPPED" ] && exit 3
cd "$R/tt-bio" || exit 1
SPD_GRADE_JOBS=4 "$PY" perf/spd/grade.py "$RUN"/grade/n0/c* "$RUN"/grade/bres2/c* --base n0 --test bres2 \
  --mode normal --data /home/ttuser/bzg/bzg-precision-graded/spd-data --out "$RUN/grade.md" > "$RUN/grade.log" 2>&1
echo "rc=$? $(date -u +%FT%TZ)" > "$RUN/SCORED"
