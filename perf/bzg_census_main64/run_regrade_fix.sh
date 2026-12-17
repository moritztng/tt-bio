#!/bin/bash
# bzg-census-main64: re-grade and re-time pair_trans_pb AFTER the SFPU-init fix (be95208d4f).
# Only the ptpb arm reruns: the fix touches pair_trans_pb's compute kernel alone, so the n0 reference
# trees from grade_ptpb1/2 (same tree otherwise, seeds 101-104 and 105-108) stand.
#   chip 16: ptpb seeds 101-104 now
#   chip 11: ptpb seeds 105-108 once the empty-MSA fixture (out/fix_verify) has passed (pLDDT < 0.45)
#   then the pooled 88-fold grade vs n0, then the locked 4-pair B=8 ABBA on chip 16.
# NEVER runs tt-smi -r / glx_reset. guard.sh before every launch and every 5 min.
set -u
ROOT=/home/ttuser/bzg/bzg-census-main64
TREE=$ROOT/tt-bio
R1=$ROOT/out/grade_ptpb1
R2=$ROOT/out/grade_ptpb2
RUN=$ROOT/out/grade_fix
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
bash "$GUARD" >/dev/null 2>&1 || stop "guard failed before launch"

fold() {  # chip seed
    local chip=$1 seed=$2 out=$RUN/ptpb/c$1
    [ -s "$out/done" ] && { log "skip ptpb c$chip: done"; return 0; }
    bash "$GUARD" >/dev/null 2>&1 || stop "guard failed before c$chip"
    mkdir -p "$out" "$ROOT/mcache/regrade-c$chip"
    log "start ptpb c$chip seed $seed"
    flock "/tmp/bzg-chip-$chip.lock" taskset -c "$chip,$((chip + 32))" \
        env PYTHONPATH="$TREE" TT_METAL_CACHE="$ROOT/mcache/regrade-c$chip" \
            TT_VISIBLE_DEVICES="$chip" TT_BIO_LEASE_CARDS="$chip" \
            TT_BIO_LEASE_HOLDER=worker:bzg-census-main64 \
            timeout 14400 "$PY" perf/spd/bench.py --model boltz2 \
            --data "$DATA" --out "$out" --chip "$chip" --arm "ptpb:L=+pair_trans_pb" \
            --inputs "$IN" --seed "$seed" --warm 3 > "$out/bench.log" 2>&1 \
        && date -u +%FT%TZ > "$out/done"
    log "end ptpb c$chip done=$([ -s "$out/done" ] && echo 1 || echo 0)"
}

fold 16 101 &
P16=$!
(
    for _ in $(seq 1 120); do [ -e "$ROOT/out/fix_verify/DONE" ] && break; sleep 30; done
    ok=$(python3 -c "
import json
try: print(1 if json.load(open('$ROOT/out/fix_verify/fold.json'))['batched_mean_plddt'] < 0.45 else 0)
except Exception: print(0)")
    if [ "$ok" = 1 ]; then fold 11 105; else log "fixture not passed, chip 11 seeds 105-108 NOT run"; echo fixture > "$RUN/NO_C11"; fi
) &
P11=$!

while kill -0 $P16 2>/dev/null || kill -0 $P11 2>/dev/null; do
    sleep 300 & wait $!
    bash "$GUARD" >/dev/null 2>&1 || stop "guard tripped during folds"
done
log "folds finished"

export SPD_GRADE_JOBS=8
DIRS=("$R1/n0/c17" "$R2/n0/c17")
TESTS=()
[ -s "$RUN/ptpb/c16/done" ] && TESTS+=("$RUN/ptpb/c16")
[ -s "$RUN/ptpb/c11/done" ] && TESTS+=("$RUN/ptpb/c11")
[ ${#TESTS[@]} -gt 0 ] || stop "no ptpb fold set finished"
[ ${#TESTS[@]} -eq 1 ] && DIRS=("$R1/n0/c17")
"$GRADEPY" perf/spd/grade.py "${DIRS[@]}" "${TESTS[@]}" --base n0 --test ptpb --mode normal \
    --data "$DATA" --out "$RUN/grade_ptpb_fix.md" > "$RUN/grade_ptpb_fix.log" 2>&1
log "grade rc=$? verdict=$(grep -m1 'VERDICT' "$RUN/grade_ptpb_fix.md" 2>/dev/null)"
date -u +%FT%TZ > "$RUN/SCORED"

bash "$GUARD" >/dev/null 2>&1 || stop "guard tripped before ABBA"
log "ABBA ptpb on chip 16"
"$PY" perf/bzg_census_main64/abba_b8.py --mode abba --repo-a "$TREE" --repo-b "$TREE" \
    --chip 16 --cores 16,48 --batch 8 --pairs 4 --max-load 24 --quiet-wait 300 --guard "$GUARD" \
    --levers "+pair_trans_pb" --out "$RUN/abba_ptpb_fix.json" > "$RUN/abba_ptpb_fix.log" 2>&1 \
    && date -u +%FT%TZ > "$RUN/abba.done"
log "ABBA done=$([ -s "$RUN/abba.done" ] && echo 1 || echo 0)"
date -u +%FT%TZ > "$RUN/ALL_DONE"
log "ALL DONE"
