#!/bin/bash
# bzg-census-main64: morph the correct ztap2 replay into the wrong ztap4 P1, one change at a time (chip 11).
# already held non-finite values. Walk the fold call by call instead, find the first call whose output
# goes non-finite on a finite input, and replay THAT tensor through every LN1P / FAST_RSQRT mode.
# Arm `ref` repeats the trajectory with no lever, so a stock blow-up separates from a kernel blow-up.
# Chip 11 (chip 16 is still finishing diag_ln4's last arm).
set -u
ROOT=/home/ttuser/bzg/bzg-census-main64
TREE=$ROOT/tt-bio
OUT=$ROOT/out/ztap5
PY=/home/ttuser/bzg/env/bin/python
GUARD=/home/ttuser/bzg/census/guard.sh
mkdir -p "$OUT"
log() { echo "$(date -u +%FT%TZ) $*"; }

( cd "$TREE" && timeout 120 git fetch -q origin wk/bzg-census-main64 && git merge --ff-only -q FETCH_HEAD ) \
    || { log "STOP: could not fast-forward the tree"; echo "git" > "$OUT/STOPPED"; exit 4; }
log "tree at $(git -C "$TREE" rev-parse --short HEAD)"

for spec in "first:+pair_trans_pb"; do
    name=${spec%%:*}; levers=${spec#*:}
    [ -s "$OUT/$name.json" ] && { log "skip $name: already done"; continue; }
    bash "$GUARD" >/dev/null 2>&1 || { log "STOP: guard tripped before $name"; echo "guard" > "$OUT/STOPPED"; exit 3; }
    mkdir -p "$ROOT/mcache/ztap5-$name" "$ROOT/tmp/ztap5-$name"
    flock "/tmp/bzg-chip-11.lock" taskset -c 11,43 \
        env "TT_BIO_LEVERS=$levers" PYTHONPATH="$TREE" \
        TT_VISIBLE_DEVICES=11 TT_BIO_LEASE_CARDS=11 TT_BIO_LEASE_HOLDER=worker:bzg-census-main64 \
        TT_METAL_CACHE="$ROOT/mcache/ztap5-$name" TMPDIR="$ROOT/tmp/ztap5-$name" \
        TT_BIO_CACHE=/home/ttuser/bzg/cache BOLTZ_CACHE=/home/ttuser/bzg/cache \
        OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 TORCH_NUM_THREADS=2 \
        timeout 2400 "$PY" "$TREE/perf/bzg_census_main64/ztap5.py" --repo "$TREE" \
        --out "$OUT/$name.json" > "$OUT/$name.log" 2>&1
    log "$name rc=$?"
    cat "$OUT/$name.rows.jsonl" 2>/dev/null
done
log "ZTAP4 DONE"
date -u +%FT%TZ > "$OUT/DONE"
