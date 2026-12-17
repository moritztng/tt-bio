#!/bin/bash
# bzg-census-main77: ship gate for pair_trans_pb_lofi on the #75-#77 tree.
# The only grade this lever ever had (CENSUSMAIN64 grade_ptpb2) was run on the PRE-FIX kernel, before the
# missing LLK SFPU init was fixed in be95208d4f, and its empty-MSA l512 leg blew up there. So it is re-graded
# here on the fixed tree, base = this tree's own defaults (pair_trans_pb ON), test = defaults + lofi.
# Alongside: 6 more B=8 ABBA pairs so the pooled timing CI does not rest on 12 pairs with one load-contaminated one.
# NEVER tt-smi -glx_reset. guard.sh before every launch and every 5 min.
set -u
D=/home/ttuser/bzg/bzg-census-main77
TREE=$D/tt-bio
RUN=$D/out/grade_lofi
DATA=/home/ttuser/bzg/bzg-precision-graded/spd-data
PY=/home/ttuser/bzg/env/bin/python
GRADEPY=/home/ttuser/bzg/bzg-precision-graded/gradeenv/bin/python
GUARD=/home/ttuser/bzg/census/guard.sh
IN=9TH6,9W89,9W8A,9TY2,9W3L,9LV4,9LLG,28VJ,9HL2,9DBP,9PCQ,l512
export TT_BIO_CACHE=/home/ttuser/bzg/cache BOLTZ_CACHE=/home/ttuser/bzg/cache
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2
mkdir -p "$RUN"
cd "$TREE" || exit 1
log() { echo "$(date -u +%FT%TZ) $*"; }
stop() { log "STOP: $1"; echo "$1" > "$RUN/STOPPED"
         pkill -INT -f "perf/spd/bench.py.*--out $RUN/" || true; sleep 30
         pkill -KILL -f "perf/spd/bench.py.*--out $RUN/" || true; exit 3; }
# A fleet tt-smi -r on an unbooked chip (12, 31) trips the guard for a few seconds; a real foreign user persists.
# So the watch stops only on two trips 30 s apart, and logs what tripped it.
guard_ok() { local g; g=$(bash "$GUARD" 2>&1) && return 0; log "guard trip 1: ${g:0:300}"; sleep 30
             g=$(bash "$GUARD" 2>&1) && { log "guard clean on recheck, transient"; return 0; }
             log "guard trip 2: ${g:0:300}"; return 1; }
guard_ok || stop "guard failed before launch"

fold() {  # name chip seed armspec
    local name=$1 chip=$2 seed=$3 arm=$4 out=$RUN/$1/c$2
    [ -s "$out/done" ] && { log "skip $name c$chip: done"; return 0; }
    mkdir -p "$out" "$D/mcache/grade-c$chip"
    log "start $name c$chip seed $seed"
    flock "/tmp/bzg-chip-$chip.lock" taskset -c "$chip,$((chip + 32))" \
        env PYTHONPATH="$TREE" TT_METAL_CACHE="$D/mcache/grade-c$chip" \
            TT_VISIBLE_DEVICES="$chip" TT_BIO_LEASE_CARDS="$chip" \
            TT_BIO_LEASE_HOLDER=worker:bzg-census-main77 \
            timeout 14400 "$PY" perf/spd/bench.py --model boltz2 \
            --data "$DATA" --out "$out" --chip "$chip" --arm "$arm" \
            --inputs "$IN" --seed "$seed" --warm 3 > "$out/bench.log" 2>&1 \
        && date -u +%FT%TZ > "$out/done"
    log "end $name c$chip done=$([ -s "$out/done" ] && echo 1 || echo 0)"
}

PIDS=()
fold b77_a   14 101 "b77"                        & PIDS+=($!)
fold b77_b   16 105 "b77"                        & PIDS+=($!)
fold lofi_a  17 101 "lofi77:L=+pair_trans_pb_lofi" & PIDS+=($!)
fold lofi_b   3 105 "lofi77:L=+pair_trans_pb_lofi" & PIDS+=($!)

# 6 extra ABBA pairs in the same window (2 per chip), same protocol as the first 12. Skipped once they landed.
for c in 4 10 11; do
  [ -s "$D/out/abba_lofi2_c$c.json" ] && continue
  "$PY" perf/bzg_census_main64/abba_b8.py --mode abba --repo-a "$TREE" --repo-b "$TREE" \
    --chip $c --cores $c,$((c+32)) --batch 8 --pairs 2 --max-load 48 --quiet-wait 600 \
    --guard "$GUARD" --levers "+pair_trans_pb_lofi" \
    --out "$D/out/abba_lofi2_c$c.json" > "$D/out/abba_lofi2_c$c.log" 2>&1 & PIDS+=($!)
done

while :; do
    alive=0; for p in "${PIDS[@]}"; do kill -0 "$p" 2>/dev/null && alive=1; done
    [ "$alive" = 1 ] || break
    sleep 300 & wait $!
    guard_ok || stop "guard tripped during folds"
    log "watch ok load=$(cut -d' ' -f1-2 /proc/loadavg) free=$(df -h / | awk 'NR==2{print $4}')"
done
log "folds finished"
date -u +%FT%TZ > "$RUN/GRADE_DONE"

export SPD_GRADE_JOBS=8
B=(); T=()
for d in "$RUN/b77_a/c14" "$RUN/b77_b/c16"; do [ -s "$d/done" ] && B+=("$d"); done
for d in "$RUN/lofi_a/c17" "$RUN/lofi_b/c3" ; do [ -s "$d/done" ] && T+=("$d"); done
[ ${#B[@]} -gt 0 ] && [ ${#T[@]} -gt 0 ] || stop "a grade arm produced no finished fold set"
"$GRADEPY" perf/spd/grade.py "${B[@]}" "${T[@]}" --base b77 --test lofi77 --mode normal \
    --data "$DATA" --out "$RUN/grade_lofi.md" > "$RUN/grade_lofi.log" 2>&1
log "grade rc=$? verdict=$(grep -m1 'VERDICT' "$RUN/grade_lofi.md" 2>/dev/null)"
echo "grade+abba2 done $(date -u +%FT%TZ)" > "$D/out/grade_lofi.done"
