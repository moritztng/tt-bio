#!/bin/bash
# Detached 44-fold release accuracy grade for bzg-kl-lnfuse on Galaxy .33 (chips 20, 21, 24, 25).
# Grades 4 arms in parallel (1 chip per arm, 11 complexes + l512, seeds 101-104, 5 samples, shipped trace):
#   c20: n0                                         (origin/main baseline)
#   c21: full:L=+pair_ln+pair_ln_hm+apb_qkvf_bf16   (all 3 levers)
#   c24: ln_hm:L=+pair_ln+pair_ln_hm                (L1+L2 only)
#   c25: qkvf:L=+apb_qkvf_bf16                      (L3 only)
# Plus card-independence check (x_full) of 9TH6,9HL2 seeds 101-102 on chip 20 after all arms finish.
set -u
ROOT=/home/ttuser/bzg/bzg-kl-lnfuse
TREE=${TREE:-$ROOT/tt-bio}
RUN=${RUN:-$ROOT/out/grade1}
DATA=${DATA:-/home/ttuser/bzg/bzg-precision-graded/spd-data}
PY=/home/ttuser/bzg/env/bin/python
GUARD=/home/ttuser/bzg/census/guard.sh
SEED_CACHE=${SEED_CACHE:-$ROOT/metal-cache-c20}
IN=${IN:-9TH6,9W89,9W8A,9TY2,9W3L,9LV4,9LLG,28VJ,9HL2,9DBP,9PCQ,l512}
WATCH_S=${WATCH_S:-600}

export TT_BIO_CACHE=/home/ttuser/bzg/cache BOLTZ_CACHE=/home/ttuser/bzg/cache
export OMP_NUM_THREADS=2
mkdir -p "$RUN"
cd "$TREE" || exit 1
log() { echo "$(date -u +%FT%TZ) $*"; }

bash "$GUARD" || { log "NOT LAUNCHING: guard failed"; echo "guard failed" > "$RUN/STOPPED"; exit 3; }

CHIPS=(20 21 24 25)
ARMS=("n0" "full:L=+pair_ln+pair_ln_hm+apb_qkvf_bf16" "ln_hm:L=+pair_ln+pair_ln_hm" "qkvf:L=+apb_qkvf_bf16")
PIDS=()

for i in "${!CHIPS[@]}"; do
    chip=${CHIPS[$i]}
    arm=${ARMS[$i]}
    name=${arm%%:*}
    out=$RUN/$name/c$chip
    [ -s "$out/done" ] && { log "skip $name c$chip: already done"; continue; }
    mkdir -p "$out" "$RUN/mcache"
    [ -d "$RUN/mcache/c$chip" ] || { cp -a "$SEED_CACHE" "$RUN/mcache/c$chip" 2>/dev/null || mkdir -p "$RUN/mcache/c$chip"; }
    (
        for try in 1 2 3; do
            flock "/tmp/bzg-chip-$chip.lock" \
                taskset -c "$chip,$((chip + 32))" \
                env PYTHONPATH="$TREE" TT_METAL_CACHE="$RUN/mcache/c$chip" \
                    TT_VISIBLE_DEVICES="$chip" TT_BIO_LEASE_CARDS="$chip" \
                    TT_BIO_LEASE_HOLDER=worker:bzg-kl-lnfuse \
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

# Card-independence check: re-run 9TH6,9HL2 seeds 101-102 for full on chip 20 (vs chip 21)
if bash "$GUARD" >/dev/null 2>&1; then
    xname=x_full; xchip=20; xarm="full:L=+pair_ln+pair_ln_hm+apb_qkvf_bf16"
    out=$RUN/$xname/c$xchip
    if [ ! -s "$out/done" ]; then
        mkdir -p "$out"
        flock "/tmp/bzg-chip-$xchip.lock" \
            taskset -c "$xchip,$((xchip + 32))" \
            env PYTHONPATH="$TREE" TT_METAL_CACHE="$RUN/mcache/c$xchip" \
                TT_VISIBLE_DEVICES="$xchip" TT_BIO_LEASE_CARDS="$xchip" \
                TT_BIO_LEASE_HOLDER=worker:bzg-kl-lnfuse \
                timeout 3600 "$PY" perf/spd/bench.py --model boltz2 \
                --data "$DATA" --out "$out" --chip "$xchip" --arm "$xarm" \
                --inputs 9TH6,9HL2 --seed 101 --warm 1 > "$out/bench.log" 2>&1 \
            && date -u +%FT%TZ > "$out/done"
        log "xcheck $xname c$xchip done=$([ -s "$out/done" ] && echo 1 || echo 0)"
    fi
fi

log "ALL ARMS FINISHED"
date -u +%FT%TZ > "$RUN/ALL_DONE"
