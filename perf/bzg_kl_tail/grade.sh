#!/bin/bash
# Detached 44-fold release accuracy grade for bzg-kl-tail on Galaxy .33 (chips 26, 1 = base; 27, 30 = tail).
# The tail levers are code, not latches, so the two arms are two trees: origin/main (base) vs this branch (tail).
# 11 complexes + l512, seeds 101-104, 5 samples, split in two halves per arm so each arm runs on two chips.
# Ends by grading tail against main in normal mode into $RUN/grade_tail_normal.md.
set -u
ROOT=/home/ttuser/bzg/bzg-kl-tail
TREE_A=${TREE_A:-$ROOT/tt-bio-main}
TREE_B=${TREE_B:-$ROOT/tt-bio}
# Lever spec for the test arm. With every tail site gated (apb_q64, msa_slice, s_l1, mg_bind, pwa_wt)
# the two arms can be ONE tree: the base arm folds the default set, the test arm that set plus these.
TAIL_LEVERS=${TAIL_LEVERS:-}
RUN=${RUN:-$ROOT/out/grade1}
DATA=${DATA:-/home/ttuser/bzg/bzg-precision-graded/spd-data}
PY=/home/ttuser/bzg/env/bin/python
GUARD=/home/ttuser/bzg/census/guard.sh
H1=9TH6,9W89,9W8A,9TY2,9W3L,9LV4
H2=9LLG,28VJ,9HL2,9DBP,9PCQ,l512
WATCH_S=${WATCH_S:-600}

export TT_BIO_CACHE=/home/ttuser/bzg/cache BOLTZ_CACHE=/home/ttuser/bzg/cache OMP_NUM_THREADS=2
mkdir -p "$RUN/mcache"
log() { echo "$(date -u +%FT%TZ) $*"; }
bash "$GUARD" || { log "NOT LAUNCHING: guard failed"; echo "guard failed" > "$RUN/STOPPED"; exit 3; }

# Chip assignment is swappable: the control run (SWAP=1) puts each tree on the other arm's chips,
# so a per-chip host effect separates from a real code effect.
A1=${A1:-26}; A2=${A2:-1}; B1=${B1:-27}; B2=${B2:-30}
# name chip tree inputs seed-cache
JOBS=("main $A1 $TREE_A $H1 $ROOT/out/metal-cache-ab-a-c26"
      "main $A2 $TREE_A $H2 $ROOT/out/metal-cache-ab-a-c26"
      "tail $B1 $TREE_B $H1 $ROOT/out/metal-cache-ab-b-c26"
      "tail $B2 $TREE_B $H2 $ROOT/out/metal-cache-ab-b-c26")
PIDS=()
half=0
for j in "${JOBS[@]}"; do
    read -r name chip tree inputs seed <<< "$j"
    levers=""; [ "$name" = tail ] && levers=$TAIL_LEVERS
    # Key the output on the half, not just the chip: with fewer than four free chips an arm runs both
    # halves on one chip (the per-chip flock serialises them) and two jobs must not share a directory.
    half=$((half + 1))
    out=$RUN/$name/c$chip-h$half
    [ -s "$out/done" ] && { log "skip $name c$chip: done"; continue; }
    mkdir -p "$out"
    [ -d "$RUN/mcache/c$chip" ] || cp -a "$seed" "$RUN/mcache/c$chip" 2>/dev/null || mkdir -p "$RUN/mcache/c$chip"
    (
        cd "$tree" || exit 1
        for try in 1 2; do
            flock "/tmp/bzg-chip-$chip.lock" taskset -c "$chip,$((chip + 32))" \
                env PYTHONPATH="$tree" TT_METAL_CACHE="$RUN/mcache/c$chip" TT_VISIBLE_DEVICES="$chip" \
                    TT_BIO_LEASE_CARDS="$chip" TT_BIO_LEASE_HOLDER=worker:bzg-kl-tail \
                    ${levers:+TT_BIO_LEVERS=$levers} \
                timeout 10800 "$PY" perf/spd/bench.py --model boltz2 --data "$DATA" --out "$out" \
                    --chip "$chip" --arm "$name" --inputs "$inputs" --seed 101 --warm 3 \
                    > "$out/bench.log.$try" 2>&1 \
                && { date -u +%FT%TZ > "$out/done"; break; }
            log "retry $name c$chip-h$half after attempt $try"
            [ -s "$out/bench.jsonl" ] && mv "$out/bench.jsonl" "$out/bench.jsonl.try$try"
            sleep 60
        done
        log "end $name c$chip-h$half done=$([ -s "$out/done" ] && echo 1 || echo 0)"
    ) &
    PIDS+=($!)
    log "start $name c$chip-h$half pid=$! tree=$tree inputs=$inputs"
done

while :; do
    alive=0
    for p in "${PIDS[@]}"; do kill -0 "$p" 2>/dev/null && alive=1; done
    [ "$alive" = 1 ] || break
    sleep "$WATCH_S" & wait $!
    if ! bash "$GUARD" >/dev/null 2>&1; then
        log "STOP: guard tripped"; echo "guard tripped" > "$RUN/STOPPED"
        pkill -INT -f "perf/spd/bench.py.*--out $RUN/" || true
        sleep 30; pkill -KILL -f "perf/spd/bench.py.*--out $RUN/" || true
        exit 3
    fi
    log "watch ok"
done

# The bzg env has no DockQ; the scorer imports it from the shared uv archive (DockQ 2.1.3 + parallelbar).
U=/home/ttuser/bzg/uvcache/archive-v0
cd "$TREE_B" && PYTHONPATH="$U/SuquCusBnwcYtY-6V_7b0:$U/FTQ3A76U6HeeNjWNX2fsy" "$PY" perf/spd/grade.py "$RUN/main" "$RUN/tail" --base main --test tail --mode normal \
    --data "$DATA" --out "$RUN/grade_tail_normal.md" > "$RUN/grade.log" 2>&1
log "grade rc=$?"
date -u +%FT%TZ > "$RUN/ALL_DONE"
