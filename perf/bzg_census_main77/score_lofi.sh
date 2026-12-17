#!/bin/bash
# bzg-census-main77: supervisor for the pair_trans_pb_lofi ship gate (grade + 6 extra ABBA pairs).
# The fold/ABBA processes were already launched by run_grade_lofi.sh; this waits on them, keeps the
# foreign-use guard honest every 5 min, then scores the 88-fold grade.
set -u
D=/home/ttuser/bzg/bzg-census-main77
TREE=$D/tt-bio
RUN=$D/out/grade_lofi
DATA=/home/ttuser/bzg/bzg-precision-graded/spd-data
GRADEPY=/home/ttuser/bzg/bzg-precision-graded/gradeenv/bin/python
GUARD=/home/ttuser/bzg/census/guard.sh
cd "$TREE" || exit 1
log() { echo "$(date -u +%FT%TZ) $*"; }
stop() { log "STOP: $1"; echo "$1" > "$RUN/STOPPED"
         pkill -INT -f "perf/spd/bench.py.*--out $RUN/" || true; sleep 20
         pkill -KILL -f "perf/spd/bench.py.*--out $RUN/" || true; exit 3; }

deadline=$(( $(date +%s) + 18000 ))
while :; do
    running=$(pgrep -fc "bench.py.*--out $RUN/|abba_b8.py.*abba_lofi2" || true)
    [ "${running:-0}" = 0 ] && { log "all jobs finished"; break; }
    # The deadline never kills a fold: it only ends the watch, so a relaunch can score what finished.
    [ "$(date +%s)" -gt "$deadline" ] && { log "deadline passed with $running jobs alive, leaving them running"; exit 4; }
    sleep 300 & wait $!
    bash "$GUARD" >/dev/null 2>&1 || stop "guard tripped during folds"
    log "watch ok running=$running load=$(cut -d' ' -f1-2 /proc/loadavg) free=$(df -h / | awk 'NR==2{print $4}')"
done
date -u +%FT%TZ > "$RUN/GRADE_DONE"

export SPD_GRADE_JOBS=8
B=(); T=()
for d in "$RUN/b77_a/c14" "$RUN/b77_b/c16"; do [ -s "$d/done" ] && B+=("$d"); done
for d in "$RUN/lofi_a/c17" "$RUN/lofi_b/c3"; do [ -s "$d/done" ] && T+=("$d"); done
log "base sets ${#B[@]} test sets ${#T[@]}"
[ ${#B[@]} -gt 0 ] && [ ${#T[@]} -gt 0 ] || stop "a grade arm produced no finished fold set"
"$GRADEPY" perf/spd/grade.py "${B[@]}" "${T[@]}" --base b77 --test lofi77 --mode normal \
    --data "$DATA" --out "$RUN/grade_lofi.md" > "$RUN/grade_lofi.log" 2>&1
log "grade rc=$? verdict=$(grep -m1 'VERDICT' "$RUN/grade_lofi.md" 2>/dev/null)"
echo "grade+abba2 done $(date -u +%FT%TZ)" > "$D/out/grade_lofi.done"
