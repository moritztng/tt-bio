#!/bin/bash
# bzg-census-main64 Phase 3b: score the finished 48-fold grades first (host CPU), then run the
# locked 4-pair B=8 ABBA for pair_trans_pb, and the LoFi ABBA only if the LoFi grade passed.
# Load gate raised to 24 (64-core host, pressure full=0) so legs stop burning the 1200 s quiet wait.
set -u
ROOT=/home/ttuser/bzg/bzg-census-main64
TREE=$ROOT/tt-bio
RUN=$ROOT/out/grade_ptpb1
DATA=/home/ttuser/bzg/bzg-precision-graded/spd-data
PY=/home/ttuser/bzg/env/bin/python
GUARD=/home/ttuser/bzg/census/guard.sh
export TT_BIO_CACHE=/home/ttuser/bzg/cache BOLTZ_CACHE=/home/ttuser/bzg/cache
export SPD_GRADE_JOBS=8
cd "$TREE" || exit 1
log() { echo "$(date -u +%FT%TZ) $*"; }
bash "$GUARD" || { log "NOT LAUNCHING: guard failed"; echo "guard failed" > "$RUN/STOPPED"; exit 3; }

score() {  # name test_dir test_arm
    local name=$1 dir=$2 arm=$3
    [ -s "$RUN/grade_$name.md" ] && { log "skip $name: already scored"; return; }
    "$PY" perf/spd/grade.py "$RUN/n0/c17" "$dir" --base n0 --test "$arm" --mode normal \
        --data "$DATA" --out "$RUN/grade_$name.md" > "$RUN/grade_$name.log" 2>&1
    log "grade $name rc=$? verdict=$(grep -m1 'VERDICT' "$RUN/grade_$name.md" 2>/dev/null)"
}
score ptpb "$RUN/ptpb/c18" ptpb
score lofi "$RUN/ptpb_lofi/c19" ptpb_lofi
date -u +%FT%TZ > "$RUN/SCORED"

abba() {  # mode levers chip cores
    local mode=$1 lv=$2 chip=$3 cores=$4
    [ -s "$RUN/abba_${mode}.done" ] && { log "skip abba $mode: done"; return; }
    bash "$GUARD" >/dev/null 2>&1 || { log "STOP: guard tripped before abba $mode"; echo "guard tripped" > "$RUN/STOPPED"; return 3; }
    log "ABBA $mode on chip $chip (max-load 24, quiet-wait 300)"
    "$PY" perf/bzg_census_main64/abba_b8.py \
        --mode abba --repo-a "$TREE" --repo-b "$TREE" \
        --chip "$chip" --cores "$cores" --batch 8 --pairs 4 \
        --max-load 24 --quiet-wait 300 --guard "$GUARD" \
        --levers "$lv" --out "$RUN/abba_${mode}.json" \
        > "$RUN/abba_${mode}.log" 2>&1 \
        && date -u +%FT%TZ > "$RUN/abba_${mode}.done"
    log "ABBA $mode done=$([ -s "$RUN/abba_${mode}.done" ] && echo 1 || echo 0)"
}

abba ptpb "+pair_trans_pb" 16 16,48
if grep -q "VERDICT blackhole: PASS" "$RUN/grade_lofi.md" 2>/dev/null; then
    abba ptpb_lofi "+pair_trans_pb+pair_trans_pb_lofi" 16 16,48
else
    log "LoFi grade is not PASS, skipping its ABBA"
fi
log "ALL PHASES FINISHED"
date -u +%FT%TZ > "$RUN/ALL_DONE"
