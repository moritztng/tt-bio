#!/bin/bash
# Which trunk-tail lever broke the 44-fold grade? One fold of one deep-MSA complex per lever, one lever on
# at a time, read off pLDDT: main (a0e02dee) gives 0.87627 on 9TH6 seed 101, the whole stack gave 0.47087.
# Runs the configs round-robin over the booked chips, one at a time per chip behind the chip lock.
# Usage: bisect.sh [input] ; results land in $RUN/<config>/bench.jsonl and are summarised by report_bisect.py.
set -u
ROOT=/home/ttuser/bzg/bzg-kl-tail
TREE=$ROOT/tt-bio
RUN=${RUN:-$ROOT/out/bisect1}
DATA=${DATA:-/home/ttuser/bzg/bzg-precision-graded/spd-data}
PY=/home/ttuser/bzg/env/bin/python
GUARD=/home/ttuser/bzg/census/guard.sh
INPUT=${1:-9TH6}
CHIPS=(26 27 1 30)
# name:lever spec ("" = the branch default, which after the gating commit must fold exactly like main)
# `pbk_tz8` (the permute_back_pk 8-tile tilize block) was the broken site and is gone from the tree:
# on its own it read 9TH6 pLDDT 0.46691 against the all-off 0.86466, which is the whole stack's failure.
CONFIGS=("none:" "msa_slice:+msa_slice" "pwa_wt:+pwa_wt" "s_l1:+s_l1"
         "apb_q64:+apb_q64" "mg_bind:+mg_bind")

mkdir -p "$RUN"
export TT_BIO_CACHE=/home/ttuser/bzg/cache BOLTZ_CACHE=/home/ttuser/bzg/cache OMP_NUM_THREADS=2
log() { echo "$(date -u +%FT%TZ) $*"; }
bash "$GUARD" || { log "NOT LAUNCHING: guard failed"; exit 3; }

for i in "${!CHIPS[@]}"; do
    chip=${CHIPS[$i]}
    (
        for j in "${!CONFIGS[@]}"; do
            [ $((j % ${#CHIPS[@]})) = "$i" ] || continue
            name=${CONFIGS[$j]%%:*}
            spec=${CONFIGS[$j]#*:}
            out=$RUN/$name
            [ -s "$out/done" ] && { log "skip $name: done"; continue; }
            mkdir -p "$out" "$RUN/mcache/$name"
            bash "$GUARD" || { log "STOP before $name: guard"; exit 3; }
            log "start $name chip=$chip levers='${spec:-default}'"
            flock "/tmp/bzg-chip-$chip.lock" taskset -c "$chip,$((chip + 32))" \
                env PYTHONPATH="$TREE" TT_METAL_CACHE="$RUN/mcache/$name" TT_VISIBLE_DEVICES="$chip" \
                    TT_BIO_LEASE_CARDS="$chip" TT_BIO_LEASE_HOLDER=worker:bzg-kl-tail \
                    ${spec:+TT_BIO_LEVERS=$spec} \
                timeout 3600 "$PY" perf/spd/bench.py --model boltz2 --data "$DATA" --out "$out" \
                    --chip "$chip" --arm "$name" --inputs "$INPUT" --seed 101 --warm 1 \
                    > "$out/bench.log" 2>&1 \
                && date -u +%FT%TZ > "$out/done"
            log "end $name done=$([ -s "$out/done" ] && echo 1 || echo 0)"
        done
    ) &
done
wait
date -u +%FT%TZ > "$RUN/ALL_DONE"
log "all configs finished"
