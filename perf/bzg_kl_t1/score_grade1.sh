#!/bin/bash
# Score the finished bzg-kl-t1 44-fold normal grade: lut2z (Champion C) and poly6 (Fallback A),
# each against the base arm (origin/main BH_LEVERS_NORMAL).  Host CPU only, no chip work, capped
# at SPD_GRADE_JOBS so it stays polite while the B=8 ABBA timing run holds chip 10.
set -u
ROOT=/home/ttuser/bzg/bzg-kl-t1
TREE=${TREE:-$ROOT/tt-bio}
RUN=${RUN:-$ROOT/out/grade1}
DATA=${DATA:-/home/ttuser/bzg/bzg-precision-graded/spd-data}
PY=${PY:-/home/ttuser/bzg/bzg-precision-graded/gradeenv/bin/python}

export SPD_GRADE_JOBS=${SPD_GRADE_JOBS:-6}
cd "$TREE" || exit 1
log() { echo "$(date -u +%FT%TZ) $*"; }

[ -s "$RUN/ALL_DONE" ] || { log "give up: no ALL_DONE"; exit 3; }

score() {  # name test_dir test_arm
    local name=$1 dir=$2 arm=$3
    [ -s "$RUN/grade_$name.md" ] && { log "skip $name: already scored"; return; }
    nice -n 10 "$PY" perf/spd/grade.py "$RUN/base/c0" "$dir" --base base --test "$arm" --mode normal \
        --data "$DATA" --out "$RUN/grade_$name.md" > "$RUN/grade_$name.log" 2>&1
    log "grade $name rc=$? verdict=$(grep -m1 -i '^\(VERDICT\|SUMMARY\)' "$RUN/grade_$name.md" 2>/dev/null)"
}

score lut2z "$RUN/lut2z/c2" lut2z
score poly6 "$RUN/poly6/c3" poly6
log "SCORING DONE"
date -u +%FT%TZ > "$RUN/SCORED"
