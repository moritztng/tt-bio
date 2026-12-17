#!/bin/bash
# Score the lx arm against the n0 folds run.sh and run8.sh already produced, per set and per seed block:
# grade_lx4_<set>.md on seeds 101-104, grade_lx8_<set>.md over all eight. The n0 dirs live in the other
# tree's run dir; grade.py pairs by complex and seed, not by directory, and the base arm is bit-identical
# across the two trees (digest 424c17339d30b291 on both).
# NOTE the two trees name their lanes differently: run.sh wrote the 101-104 block as n0/c<chip> (no seed
# suffix) and run8.sh wrote 105-108 as n0/c<chip>s105, while run_lx.sh suffixes every block. An earlier
# version of this script globbed n0/c*s101 for the first block, matched nothing, and silently scored
# nothing at all. Select the first block by excluding the s105 lanes instead.
set -u
LX=/home/ttuser/bzg/bzg-kl-joules-lx
BASE=/home/ttuser/bzg/bzg-kl-joules
RUN=$LX/grade
PY=/home/ttuser/bzg/bzg-precision-graded/gradeenv/bin/python
cd "$LX/tt-bio" || exit 1

dirs4() {  # the seeds 101-104 lanes of both arms for set $1
  local s=$1 d
  for d in "$RUN/$s"/lx/c*s101; do echo "$d"; done
  for d in "$BASE/grade/$s"/n0/c*; do case "$d" in *s105) ;; *) echo "$d";; esac; done
}
dirs8() { local s=$1 d; for d in "$RUN/$s"/lx/c* "$BASE/grade/$s"/n0/c*; do echo "$d"; done; }

score() {  # score SET 4|8
  local s=$1 tag=$2 d
  local out=$RUN/grade_lx${tag}_$s.md
  [ -s "$out" ] && return 0
  local dirs=(); mapfile -t dirs < <(dirs$tag "$s")
  [ ${#dirs[@]} -gt 0 ] || return 1
  for d in "${dirs[@]}"; do [ -s "$d/done" ] || return 1; done
  SPD_GRADE_JOBS=8 "$PY" perf/spd/grade.py "${dirs[@]}" \
    --base n0 --test lx --mode normal --data /home/ttuser/bzg/bzg-precision-graded/spd-data \
    --out "$out" > "$RUN/grade_lx${tag}_$s.log" 2>&1
  echo "rc=$? $(date -u +%FT%TZ) $s lx-$tag" >> "$RUN/SCORED"
}
all() { score g512 4; score g11 4; score g512 8; score g11 8; }
while [ ! -e "$RUN/RUNLX_DONE" ] && [ ! -e "$RUN/STOPPED" ]; do all; sleep 120; done
all
