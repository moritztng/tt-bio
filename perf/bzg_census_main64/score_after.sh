#!/bin/bash
# Waits for run_grade_and_abba.sh to finish (ALL_DONE), then scores both 48-fold BH normal grades
# (pair_trans_pb HiFi2 and LoFi, each vs the n0 arm) with perf/spd/grade.py. No chip work: host CPU only,
# capped at SPD_GRADE_JOBS so it stays polite on a shared .33 that other BZG rows are folding on.
set -u
ROOT=/home/ttuser/bzg/bzg-census-main64
TREE=${TREE:-$ROOT/tt-bio}
RUN=${RUN:-$ROOT/out/grade_ptpb1}
DATA=${DATA:-/home/ttuser/bzg/bzg-precision-graded/spd-data}
PY=/home/ttuser/bzg/env/bin/python
DEADLINE=$(( $(date +%s) + 14400 ))

export SPD_GRADE_JOBS=${SPD_GRADE_JOBS:-8}
cd "$TREE" || exit 1
log() { echo "$(date -u +%FT%TZ) $*"; }

while [ ! -s "$RUN/ALL_DONE" ]; do
    for f in STOPPED FAILED; do
        [ -s "$RUN/$f" ] && { log "give up: $f present ($(cat "$RUN/$f"))"; exit 3; }
    done
    [ "$(date +%s)" -gt "$DEADLINE" ] && { log "give up: deadline, no ALL_DONE"; exit 4; }
    sleep 60
done
log "ALL_DONE seen, scoring"

score() {  # name test_dir test_arm
    local name=$1 dir=$2 arm=$3
    [ -s "$RUN/grade_$name.md" ] && { log "skip $name: already scored"; return; }
    "$PY" perf/spd/grade.py "$RUN/n0/c17" "$dir" --base n0 --test "$arm" --mode normal \
        --data "$DATA" --out "$RUN/grade_$name.md" > "$RUN/grade_$name.log" 2>&1
    log "grade $name rc=$? verdict=$(grep -m1 -i '^VERDICT' "$RUN/grade_$name.md" 2>/dev/null)"
}

score ptpb "$RUN/ptpb/c18" ptpb
score lofi "$RUN/ptpb_lofi/c19" ptpb_lofi
log "SCORING DONE"
date -u +%FT%TZ > "$RUN/SCORED"
