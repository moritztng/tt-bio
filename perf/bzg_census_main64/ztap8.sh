#!/bin/bash
# bzg-census-main64: save call 0's real arguments, then replay them in a clean process (chip 11).
set -u
ROOT=/home/ttuser/bzg/bzg-census-main64
TREE=$ROOT/tt-bio
OUT=$ROOT/out/ztap8
PT=$ROOT/out/ztap8/call0.pt
PY=/home/ttuser/bzg/env/bin/python
GUARD=/home/ttuser/bzg/census/guard.sh
mkdir -p "$OUT"
log() { echo "$(date -u +%FT%TZ) $*"; }

( cd "$TREE" && timeout 120 git fetch -q origin wk/bzg-census-main64 && git merge --ff-only -q FETCH_HEAD ) \
    || { log "STOP: could not fast-forward the tree"; echo "git" > "$OUT/STOPPED"; exit 4; }
log "tree at $(git -C "$TREE" rev-parse --short HEAD)"

for mode in save replay; do
    [ "$mode" = replay ] && [ ! -s "$PT" ] && { log "STOP: no $PT"; exit 5; }
    bash "$GUARD" >/dev/null 2>&1 || { log "STOP: guard tripped before $mode"; echo "guard" > "$OUT/STOPPED"; exit 3; }
    mkdir -p "$ROOT/mcache/ztap8-$mode" "$ROOT/tmp/ztap8-$mode"
    flock "/tmp/bzg-chip-11.lock" taskset -c 11,43 \
        env "TT_BIO_LEVERS=+pair_trans_pb" PYTHONPATH="$TREE" \
        TT_VISIBLE_DEVICES=11 TT_BIO_LEASE_CARDS=11 TT_BIO_LEASE_HOLDER=worker:bzg-census-main64 \
        TT_METAL_CACHE="$ROOT/mcache/ztap8-$mode" TMPDIR="$ROOT/tmp/ztap8-$mode" \
        TT_BIO_CACHE=/home/ttuser/bzg/cache BOLTZ_CACHE=/home/ttuser/bzg/cache \
        OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 TORCH_NUM_THREADS=2 \
        timeout 2400 "$PY" "$TREE/perf/bzg_census_main64/ztap8.py" --repo "$TREE" --mode "$mode" \
        --pt "$PT" --out "$OUT/$mode.json" > "$OUT/$mode.log" 2>&1
    log "$mode rc=$?"
    cat "$OUT/$mode.rows.jsonl" 2>/dev/null
done
log "ZTAP8 DONE"
date -u +%FT%TZ > "$OUT/DONE"
