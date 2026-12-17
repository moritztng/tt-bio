#!/bin/bash
# Score the bzg-kl-joules grade (n0 vs gh2, cropped 512 set and 11-set) as each set's lanes finish.
# The `bzg/env` python has no DockQ, so grade.py runs under the graded row's gradeenv.
set -u
R=/home/ttuser/bzg/bzg-kl-joules
RUN=$R/grade
PY=/home/ttuser/bzg/bzg-precision-graded/gradeenv/bin/python
cd "$R/tt-bio" || exit 1
score() {  # score SET
  local s=$1
  [ -s "$RUN/grade_$s.md" ] && return 0
  for d in "$RUN/$s"/n0/c* "$RUN/$s"/gh2/c*; do [ -s "$d/done" ] || return 1; done
  SPD_GRADE_JOBS=4 "$PY" perf/spd/grade.py "$RUN/$s"/n0/c* "$RUN/$s"/gh2/c* --base n0 --test gh2 \
    --mode normal --data /home/ttuser/bzg/bzg-precision-graded/spd-data --out "$RUN/grade_$s.md" \
    > "$RUN/grade_$s.log" 2>&1
  echo "rc=$? $(date -u +%FT%TZ) $s" >> "$RUN/SCORED"
}
while [ ! -e "$RUN/ALL_DONE" ] && [ ! -e "$RUN/STOPPED" ]; do score g512; score g11; sleep 120; done
score g512; score g11
