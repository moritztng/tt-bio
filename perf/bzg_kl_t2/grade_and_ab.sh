#!/bin/bash
# Detached 4-chip 48-fold release accuracy grade + 20-CIF cross-chip parity + locked B=8 ABBA for bzg-kl-t2.
# Booked chips on .33: 6, 7, 20, 21.
#   c6 : n0                                  (origin/main PR #62 baseline)
#   c7 : e1f1h2  (EXT=1, FOLD=1, FID=2)      +trimul_t2_zgate
#   c20: e2f0h2  (EXT=2, FOLD=0, FID=2)      +trimul_t2_zgate
#   c21: e1f1h3  (EXT=1, FOLD=1, FID=3)      +trimul_t2_zgate
# Then: 20-CIF cross-chip parity on c6 for e1f1h2 & e2f0h2 (vs c7/c20), grade.py reports, and locked B=8 ABBA on c6.
set -u
ROOT=/home/ttuser/bzg/bzg-kl-t2
TREE=${TREE:-$ROOT/tt-bio}
RUN=${RUN:-$ROOT/out/grade1}
DATA=${DATA:-/home/ttuser/bzg/bzg-precision-graded/spd-data}
PY=/home/ttuser/bzg/env/bin/python
GUARD=/home/ttuser/bzg/census/guard.sh
IN=${IN:-9TH6,9W89,9W8A,9TY2,9W3L,9LV4,9LLG,28VJ,9HL2,9DBP,9PCQ,l512}
WATCH_S=${WATCH_S:-300}

export TT_BIO_CACHE=/home/ttuser/bzg/cache BOLTZ_CACHE=/home/ttuser/bzg/cache
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 TORCH_NUM_THREADS=2
mkdir -p "$RUN" "$ROOT/mcache" "$ROOT/tmp"
cd "$TREE" || exit 1
log() { echo "$(date -u +%FT%TZ) $*"; }

bash "$GUARD" || { log "NOT LAUNCHING: guard failed"; echo "guard failed" > "$RUN/STOPPED"; exit 3; }

CHIPS=(6 7 20 21)
NAMES=(n0 e1f1h2 e2f0h2 e1f1h3)
ARMS=("n0" "e1f1h2:L=+trimul_t2_zgate" "e2f0h2:L=+trimul_t2_zgate" "e1f1h3:L=+trimul_t2_zgate")
EXTS=(0 1 2 1)
FOLDS=(0 1 0 1)
FIDS=(3 2 2 3)
PIDS=()

for i in "${!CHIPS[@]}"; do
    chip=${CHIPS[$i]}
    name=${NAMES[$i]}
    arm=${ARMS[$i]}
    ext=${EXTS[$i]}
    fold=${FOLDS[$i]}
    fid=${FIDS[$i]}
    out=$RUN/$name/c$chip
    [ -s "$out/done" ] && { log "skip $name c$chip: already done"; continue; }
    mkdir -p "$out" "$ROOT/mcache/c$chip" "$ROOT/tmp/c$chip"
    (
        for try in 1 2 3; do
            flock "/tmp/bzg-chip-$chip.lock" \
                taskset -c "$chip,$((chip + 32))" \
                env PYTHONPATH="$TREE" TT_METAL_CACHE="$ROOT/mcache/c$chip" TMPDIR="$ROOT/tmp/c$chip" \
                    TT_VISIBLE_DEVICES="$chip" TT_BIO_LEASE_CARDS="$chip" \
                    TT_BIO_LEASE_HOLDER=worker:bzg-kl-t2 \
                    TT_BIO_T2_ZGATE_EXT="$ext" TT_BIO_T2_ZGATE_FOLD="$fold" TT_BIO_T2_ZGATE_FID="$fid" \
                    timeout 14400 "$PY" perf/spd/bench.py --model boltz2 \
                    --data "$DATA" --out "$out" --chip "$chip" --arm "$arm" \
                    --inputs "$IN" --seed 101 --warm 3 > "$out/bench.log.$try" 2>&1 \
                && { date -u +%FT%TZ > "$out/done"; break; }
            log "retry $name c$chip after attempt $try"
            [ -s "$out/bench.jsonl" ] && mv "$out/bench.jsonl" "$out/bench.jsonl.try$try"
            if grep -q "active ethernet core" "$out/bench.log.$try" 2>/dev/null; then
                flock /tmp/bzg-reset.lock \
                    env -u TT_VISIBLE_DEVICES PATH=/home/ttuser/bzg/env/bin:$PATH \
                    timeout 300 tt-smi -r "$chip" >> "$out/reset.log" 2>&1
            fi
            sleep $((60 * try))
        done
        log "end $name c$chip done=$([ -s "$out/done" ] && echo 1 || echo 0)"
    ) &
    PIDS+=($!)
    log "start $name c$chip pid=$! arm=$arm ext=$ext fold=$fold fid=$fid"
done

while :; do
    alive=0
    for p in "${PIDS[@]}"; do kill -0 "$p" 2>/dev/null && alive=1; done
    [ "$alive" = 1 ] || break
    sleep "$WATCH_S" &
    wait $!
    if ! bash "$GUARD" >/dev/null 2>&1; then
        log "STOP: guard tripped"
        echo "guard tripped" > "$RUN/STOPPED"
        pkill -INT -f "perf/spd/bench.py.*--out $RUN/" || true
        sleep 30
        pkill -KILL -f "perf/spd/bench.py.*--out $RUN/" || true
        exit 3
    fi
    log "watch ok"
done

# Run grade.py for all 3 candidate arms against n0
for name in e1f1h2 e2f0h2 e1f1h3; do
    case $name in
        e1f1h2) c=7 ;;
        e2f0h2) c=20 ;;
        e1f1h3) c=21 ;;
    esac
    if [ -s "$RUN/n0/c6/done" ] && [ -s "$RUN/$name/c$c/done" ]; then
        "$PY" perf/spd/grade.py "$RUN/n0/c6" "$RUN/$name/c$c" \
            --base n0 --test "$name" --mode normal --data "$DATA" \
            --out "$RUN/grade_${name}_normal.md" \
            > "$RUN/grade_${name}.log" 2>&1 || true
        log "graded $name -> $RUN/grade_${name}_normal.md"
    fi
done

# 20-CIF cross-chip parity on chip 6 (vs chip 7 for e1f1h2, vs chip 20 for e2f0h2)
for spec in "e1f1h2:1:1:2" "e2f0h2:2:0:2"; do
    IFS=: read -r name ext fold fid <<< "$spec"
    bash "$GUARD" >/dev/null 2>&1 || { log "STOP: guard tripped before xcheck"; exit 3; }
    out=$RUN/x_${name}/c6
    if [ ! -s "$out/done" ]; then
        mkdir -p "$out"
        flock "/tmp/bzg-chip-6.lock" \
            taskset -c 6,38 \
            env PYTHONPATH="$TREE" TT_METAL_CACHE="$ROOT/mcache/c6" TMPDIR="$ROOT/tmp/c6" \
                TT_VISIBLE_DEVICES=6 TT_BIO_LEASE_CARDS=6 \
                TT_BIO_LEASE_HOLDER=worker:bzg-kl-t2 \
                TT_BIO_T2_ZGATE_EXT="$ext" TT_BIO_T2_ZGATE_FOLD="$fold" TT_BIO_T2_ZGATE_FID="$fid" \
                timeout 3600 "$PY" perf/spd/bench.py --model boltz2 \
                --data "$DATA" --out "$out" --chip 6 --arm "${name}:L=+trimul_t2_zgate" \
                --inputs 9TH6,9HL2 --seed 101 --warm 1 > "$out/bench.log" 2>&1 \
            && date -u +%FT%TZ > "$out/done"
        log "xcheck $name c6 done=$([ -s "$out/done" ] && echo 1 || echo 0)"
    fi
done

# Locked 4-pair B=8 cfcb_512 ABBA on chip 6 for e1f1h2 and e2f0h2 (chips 7,20,21 idle)
for spec in "e1f1h2:1:1:2" "e2f0h2:2:0:2" "e1f1h3:1:1:3"; do
    IFS=: read -r name ext fold fid <<< "$spec"
    bash "$GUARD" >/dev/null 2>&1 || { log "STOP: guard tripped before ab_$name"; exit 3; }
    jout=$ROOT/out/ab_b8_${name}_c6.json
    [ -s "$jout" ] && { log "skip ab_$name: already done"; continue; }
    flock "/tmp/bzg-chip-6.lock" \
        taskset -c 6,38 \
        env PYTHONPATH="$TREE" TT_METAL_CACHE="$ROOT/mcache/c6" TMPDIR="$ROOT/tmp/c6" \
            TT_VISIBLE_DEVICES=6 TT_BIO_LEASE_CARDS=6 \
            TT_BIO_LEASE_HOLDER=worker:bzg-kl-t2 \
            TT_BIO_T2_ZGATE_EXT="$ext" TT_BIO_T2_ZGATE_FOLD="$fold" TT_BIO_T2_ZGATE_FID="$fid" \
            timeout 3600 "$PY" -u perf/bzg_kl_t2/ab_b8.py --pairs 4 --out "$jout" \
            > "$ROOT/out/ab_b8_${name}_c6.log" 2>&1 || true
    log "ab_$name done rc=$?"
done

log "ALL ARMS + XCHECK + ABBA FINISHED"
date -u +%FT%TZ > "$RUN/ALL_DONE"
