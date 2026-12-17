#!/bin/bash
# Score both bzg-kl-joules grade sets over the pooled 8 seeds (101-104 from run.sh, 105-108 from run8.sh).
set -u
R=/home/ttuser/bzg/bzg-kl-joules
RUN=$R/grade
PY=/home/ttuser/bzg/bzg-precision-graded/gradeenv/bin/python
cd "$R/tt-bio" || exit 1
score() {  # score SET
  local s=$1
  [ -s "$RUN/grade8_$s.md" ] && return 0
  for d in "$RUN/$s"/n0/c*s105 "$RUN/$s"/gh2/c*s105; do [ -s "$d/done" ] || return 1; done
  SPD_GRADE_JOBS=8 "$PY" perf/spd/grade.py "$RUN/$s"/n0/c* "$RUN/$s"/gh2/c* --base n0 --test gh2 \
    --mode normal --data /home/ttuser/bzg/bzg-precision-graded/spd-data --out "$RUN/grade8_$s.md" \
    > "$RUN/grade8_$s.log" 2>&1
  echo "rc=$? $(date -u +%FT%TZ) $s 8-seed" >> "$RUN/SCORED"
}
while [ ! -e "$RUN/RUN8_DONE" ] && [ ! -e "$RUN/STOPPED" ]; do score g512; score g11; sleep 120; done
score g512; score g11
