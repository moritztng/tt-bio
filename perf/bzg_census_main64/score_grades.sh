#!/bin/bash
# Score the two finished 48-fold BH normal grades with the DockQ-equipped gradeenv python.
set -u
ROOT=/home/ttuser/bzg/bzg-census-main64
TREE=$ROOT/tt-bio
RUN=$ROOT/out/grade_ptpb1
DATA=/home/ttuser/bzg/bzg-precision-graded/spd-data
PY=/home/ttuser/bzg/bzg-precision-graded/gradeenv/bin/python
export SPD_GRADE_JOBS=4
cd "$TREE" || exit 1
log() { echo "$(date -u +%FT%TZ) $*"; }
score() {
    local name=$1 dir=$2 arm=$3
    [ -s "$RUN/grade_$name.md" ] && { log "skip $name: already scored"; return; }
    "$PY" perf/spd/grade.py "$RUN/n0/c17" "$dir" --base n0 --test "$arm" --mode normal \
        --data "$DATA" --out "$RUN/grade_$name.md" > "$RUN/grade_$name.log" 2>&1
    log "grade $name rc=$? verdict=$(grep -m1 'VERDICT' "$RUN/grade_$name.md" 2>/dev/null)"
}
score ptpb "$RUN/ptpb/c18" ptpb
score lofi "$RUN/ptpb_lofi/c19" ptpb_lofi
date -u +%FT%TZ > "$RUN/SCORED"
log "SCORING DONE"
