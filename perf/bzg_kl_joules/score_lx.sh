#!/bin/bash
# Score the lx arm against the n0 folds run.sh and run8.sh already produced, per set and per seed block:
# grade_lx4_<set>.md on seeds 101-104, grade_lx8_<set>.md once 105-108 is in as well. The n0 dirs live in the
# other tree's run dir; grade.py pairs by complex and seed, and the base arm is bit-identical across the two
# trees (digest 424c17339d30b291 on both).
set -u
LX=/home/ttuser/bzg/bzg-kl-joules-lx
BASE=/home/ttuser/bzg/bzg-kl-joules
RUN=$LX/grade
PY=/home/ttuser/bzg/bzg-precision-graded/gradeenv/bin/python
cd "$LX/tt-bio" || exit 1
score() {  # score SET TAG SEED...
  local s=$1 tag=$2; shift 2
  local dirs=() d
  [ -s "$RUN/grade_lx${tag}_$s.md" ] && return 0
  for seed in "$@"; do
    for d in "$RUN/$s"/lx/c*s"$seed" "$BASE/grade/$s"/n0/c*s"$seed"; do
      [ -s "$d/done" ] || return 1
      dirs+=("$d")
    done
  done
  SPD_GRADE_JOBS=8 "$PY" perf/spd/grade.py "${dirs[@]}" \
    --base n0 --test lx --mode normal --data /home/ttuser/bzg/bzg-precision-graded/spd-data \
    --out "$RUN/grade_lx${tag}_$s.md" > "$RUN/grade_lx${tag}_$s.log" 2>&1
  echo "rc=$? $(date -u +%FT%TZ) $s lx-$tag" >> "$RUN/SCORED"
}
all() { score g512 4 101; score g11 4 101; score g512 8 101 105; score g11 8 101 105; }
while [ ! -e "$RUN/RUNLX_DONE" ] && [ ! -e "$RUN/STOPPED" ]; do all; sleep 120; done
all
