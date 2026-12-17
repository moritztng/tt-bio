#!/bin/bash
# Detached 44-fold release accuracy grade + multi-size smoke + 20-CIF cross-chip parity for bzg-kl-t1
# on Galaxy .33 booked chips 0, 2, 3, 10:
#   c0:  base:L=-trimul_t1_fgate-trimul_t1_fgmask-trimul_t1_lut2z   (origin/main BH_LEVERS_NORMAL)
#   c2:  lut2z                                                      (Champion C: IL=16 + gate_lut2z60)
#   c3:  poly6:L=-trimul_t1_lut2z                                   (Fallback A: IL=8 + poly6)
#   c10: verify_sizes.py (S=256..1024 smoke) + x_lut2z (20 CIFs vs c2) + x_poly6 (20 CIFs vs c3)
set -u
ROOT=/home/ttuser/bzg/bzg-kl-t1
TREE=${TREE:-$ROOT/tt-bio}
RUN=${RUN:-$ROOT/out/grade1}
DATA=${DATA:-/home/ttuser/bzg/bzg-precision-graded/spd-data}
PY=/home/ttuser/bzg/env/bin/python
GUARD=/home/ttuser/bzg/census/guard.sh
IN=${IN:-9TH6,9W89,9W8A,9TY2,9W3L,9LV4,9LLG,28VJ,9HL2,9DBP,9PCQ,l512}
WATCH_S=${WATCH_S:-600}

export TT_BIO_CACHE=/home/ttuser/bzg/cache BOLTZ_CACHE=/home/ttuser/bzg/cache
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 TORCH_NUM_THREADS=2
mkdir -p "$RUN"
cd "$TREE" || exit 1
log() { echo "$(date -u +%FT%TZ) $*"; }

bash "$GUARD" || { log "NOT LAUNCHING: guard failed"; echo "guard failed" > "$RUN/STOPPED"; exit 3; }

CHIPS=(0 2 3)
ARMS=("base:L=-trimul_t1_fgate-trimul_t1_fgmask-trimul_t1_lut2z" "lut2z" "poly6:L=-trimul_t1_lut2z")
PIDS=()

for i in "${!CHIPS[@]}"; do
    chip=${CHIPS[$i]}
    arm=${ARMS[$i]}
    name=${arm%%:*}
    out=$RUN/$name/c$chip
    [ -s "$out/done" ] && { log "skip $name c$chip: already done"; continue; }
    mkdir -p "$out" "$RUN/mcache/c$chip" "$ROOT/tmp/c$chip"
    (
        for try in 1 2 3; do
            flock "/tmp/bzg-chip-$chip.lock" \
                taskset -c "$chip,$((chip + 32))" \
                env PYTHONPATH="$TREE" TT_METAL_CACHE="$RUN/mcache/c$chip" TMPDIR="$ROOT/tmp/c$chip" \
                    TT_VISIBLE_DEVICES="$chip" TT_BIO_LEASE_CARDS="$chip" \
                    TT_BIO_LEASE_HOLDER=worker:bzg-kl-t1 \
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
    log "start $name c$chip pid=$! arm=$arm"
done

# Chip 10: multi-size smoke + 20-CIF cross-chip parity for lut2z and poly6
(
    chip=10
    mkdir -p "$RUN/smoke" "$RUN/mcache/c$chip" "$ROOT/tmp/c$chip"
    if [ ! -s "$RUN/smoke/done" ]; then
        flock "/tmp/bzg-chip-$chip.lock" \
            taskset -c "$chip,$((chip + 32))" \
            env PYTHONPATH="$TREE" TT_METAL_CACHE="$RUN/mcache/c$chip" TMPDIR="$ROOT/tmp/c$chip" \
                TT_VISIBLE_DEVICES="$chip" TT_BIO_LEASE_CARDS="$chip" \
                TT_BIO_LEASE_HOLDER=worker:bzg-kl-t1 \
                timeout 1800 "$PY" perf/bzg_kl_t1/verify_sizes.py > "$RUN/smoke/verify_sizes.log" 2>&1 \
            && date -u +%FT%TZ > "$RUN/smoke/done"
        log "smoke c$chip done=$([ -s "$RUN/smoke/done" ] && echo 1 || echo 0)"
    fi
    for pair in "x_lut2z|lut2z" "x_poly6|poly6:L=-trimul_t1_lut2z"; do
        xname=${pair%%|*}
        xarm=${pair#*|}
        out=$RUN/$xname/c$chip
        [ -s "$out/done" ] && continue
        bash "$GUARD" >/dev/null 2>&1 || { log "STOP c$chip: guard tripped"; exit 3; }
        mkdir -p "$out"
        flock "/tmp/bzg-chip-$chip.lock" \
            taskset -c "$chip,$((chip + 32))" \
            env PYTHONPATH="$TREE" TT_METAL_CACHE="$RUN/mcache/c$chip" TMPDIR="$ROOT/tmp/c$chip" \
                TT_VISIBLE_DEVICES="$chip" TT_BIO_LEASE_CARDS="$chip" \
                TT_BIO_LEASE_HOLDER=worker:bzg-kl-t1 \
                timeout 3600 "$PY" perf/spd/bench.py --model boltz2 \
                --data "$DATA" --out "$out" --chip "$chip" --arm "$xarm" \
                --inputs 9TH6,9HL2 --seed 101 --warm 1 > "$out/bench.log" 2>&1 \
            && date -u +%FT%TZ > "$out/done"
        log "xcheck $xname c$chip done=$([ -s "$out/done" ] && echo 1 || echo 0)"
    done
) &
PIDS+=($!)
log "start smoke+xcheck c10 pid=$!"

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

log "ALL ARMS FINISHED"
date -u +%FT%TZ > "$RUN/ALL_DONE"
