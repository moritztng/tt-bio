#!/bin/bash
# bzg-census-main64: once the sq32 fold arm lands, stop the remaining 9-minute fold arms and replay the real
# empty-MSA z through every LN1P mode against float64 instead. One run answers what six fold arms would.
set -u
ROOT=/home/ttuser/bzg/bzg-census-main64
TREE=$ROOT/tt-bio
OUT=$ROOT/out/ztap
PY=/home/ttuser/bzg/env/bin/python
GUARD=/home/ttuser/bzg/census/guard.sh
mkdir -p "$OUT"
log() { echo "$(date -u +%FT%TZ) $*"; }

log "waiting for the sq32 fold arm"
for _ in $(seq 1 60); do
    [ -s "$ROOT/out/diag_fix/sq32.json" ] && break
    [ -s "$ROOT/out/diag_fix/DONE" ] && break
    sleep 20
done
log "sq32 present=$([ -s "$ROOT/out/diag_fix/sq32.json" ] && echo 1 || echo 0); stopping the queued fold arms"
pkill -f 'bash diag_fix.sh' || true
pkill -f 'bash diag_ln1.sh' || true
sleep 3

bash "$GUARD" || { log "NOT LAUNCHING: guard failed"; echo "guard" > "$OUT/STOPPED"; exit 3; }
mkdir -p "$ROOT/mcache/ztap" "$ROOT/tmp/ztap"
flock "/tmp/bzg-chip-16.lock" taskset -c 16,48 \
    env "TT_BIO_LEVERS=+pair_trans_pb" PYTHONPATH="$TREE" \
    TT_VISIBLE_DEVICES=16 TT_BIO_LEASE_CARDS=16 TT_BIO_LEASE_HOLDER=worker:bzg-census-main64 \
    TT_METAL_CACHE="$ROOT/mcache/ztap" TMPDIR="$ROOT/tmp/ztap" \
    TT_BIO_CACHE=/home/ttuser/bzg/cache BOLTZ_CACHE=/home/ttuser/bzg/cache \
    OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 TORCH_NUM_THREADS=2 \
    timeout 3600 "$PY" "$TREE/perf/bzg_census_main64/ztap.py" --repo "$TREE" \
    --out "$OUT/ztap.json" > "$OUT/ztap.log" 2>&1
log "ztap rc=$? $(python3 -c "
import json
try:
    d=json.load(open('$OUT/ztap.json'))
    print('stats', json.dumps(d['stats']))
    for r in d['rows']: print(' ', json.dumps(r))
except Exception as e:
    print('no json:', e)
")"
log "ZTAP DONE"
date -u +%FT%TZ > "$OUT/DONE"
