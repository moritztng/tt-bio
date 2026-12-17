#!/bin/bash
# bzg-census-main64 grade round 2: 4 NEW seeds (105-108) for n0 / ptpb / ptpb_lofi on chips 17,18,19,
# then re-score each arm POOLED over both rounds (8 seeds per complex) to settle the marginal DockQ CI.
set -u
ROOT=/home/ttuser/bzg/bzg-census-main64
TREE=$ROOT/tt-bio
RUN=$ROOT/out/grade_ptpb1
RUN2=$ROOT/out/grade_ptpb2
DATA=/home/ttuser/bzg/bzg-precision-graded/spd-data
PY=/home/ttuser/bzg/env/bin/python
GRADEPY=/home/ttuser/bzg/bzg-precision-graded/gradeenv/bin/python
GUARD=/home/ttuser/bzg/census/guard.sh
IN=9TH6,9W89,9W8A,9TY2,9W3L,9LV4,9LLG,28VJ,9HL2,9DBP,9PCQ,l512
export TT_BIO_CACHE=/home/ttuser/bzg/cache BOLTZ_CACHE=/home/ttuser/bzg/cache
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2
mkdir -p "$RUN2"
cd "$TREE" || exit 1
log() { echo "$(date -u +%FT%TZ) $*"; }
bash "$GUARD" || { log "NOT LAUNCHING: guard failed"; echo "guard failed" > "$RUN2/STOPPED"; exit 3; }

CHIPS=(17 18 19)
ARMS=("n0" "ptpb:L=+pair_trans_pb" "ptpb_lofi:L=+pair_trans_pb+pair_trans_pb_lofi")
PIDS=()
for i in "${!CHIPS[@]}"; do
    chip=${CHIPS[$i]}; arm=${ARMS[$i]}; name=${arm%%:*}
    out=$RUN2/$name/c$chip
    [ -s "$out/done" ] && { log "skip $name c$chip: already done"; continue; }
    mkdir -p "$out" "$RUN2/mcache/c$chip"
    (
        flock "/tmp/bzg-chip-$chip.lock" \
            taskset -c "$chip,$((chip + 32))" \
            env PYTHONPATH="$TREE" TT_METAL_CACHE="$RUN2/mcache/c$chip" \
                TT_VISIBLE_DEVICES="$chip" TT_BIO_LEASE_CARDS="$chip" \
                TT_BIO_LEASE_HOLDER=worker:bzg-census-main64 \
                timeout 14400 "$PY" perf/spd/bench.py --model boltz2 \
                --data "$DATA" --out "$out" --chip "$chip" --arm "$arm" \
                --inputs "$IN" --seed 105 --warm 3 > "$out/bench.log" 2>&1 \
            && date -u +%FT%TZ > "$out/done"
        log "end $name c$chip done=$([ -s "$out/done" ] && echo 1 || echo 0)"
    ) &
    PIDS+=($!)
    log "start $name c$chip pid=$!"
done

while :; do
    alive=0
    for p in "${PIDS[@]}"; do kill -0 "$p" 2>/dev/null && alive=1; done
    [ "$alive" = 1 ] || break
    sleep 300 & wait $!
    if ! bash "$GUARD" >/dev/null 2>&1; then
        log "STOP: guard tripped"; echo "guard tripped" > "$RUN2/STOPPED"
        pkill -INT -f "perf/spd/bench.py.*--out $RUN2/" || true; sleep 30
        pkill -KILL -f "perf/spd/bench.py.*--out $RUN2/" || true
        exit 3
    fi
    log "watch ok"
done
log "round 2 folds finished"
date -u +%FT%TZ > "$RUN2/GRADE_DONE"

export SPD_GRADE_JOBS=8
"$GRADEPY" perf/spd/grade.py "$RUN/n0/c17" "$RUN2/n0/c17" "$RUN/ptpb/c18" "$RUN2/ptpb/c18" \
    --base n0 --test ptpb --mode normal --data "$DATA" --out "$RUN2/grade_ptpb_pooled.md" \
    > "$RUN2/grade_ptpb_pooled.log" 2>&1
log "pooled ptpb rc=$? verdict=$(grep -m1 'VERDICT' "$RUN2/grade_ptpb_pooled.md" 2>/dev/null)"
"$GRADEPY" perf/spd/grade.py "$RUN/n0/c17" "$RUN2/n0/c17" "$RUN/ptpb_lofi/c19" "$RUN2/ptpb_lofi/c19" \
    --base n0 --test ptpb_lofi --mode normal --data "$DATA" --out "$RUN2/grade_lofi_pooled.md" \
    > "$RUN2/grade_lofi_pooled.log" 2>&1
log "pooled lofi rc=$? verdict=$(grep -m1 'VERDICT' "$RUN2/grade_lofi_pooled.md" 2>/dev/null)"
date -u +%FT%TZ > "$RUN2/SCORED"
log "ALL DONE"
date -u +%FT%TZ > "$RUN2/ALL_DONE"
