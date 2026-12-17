#!/bin/bash
# bzg-census-main64: which pair_trans_pb CALL SITE moves the empty-MSA cfcb_512 fold's pLDDT 0.338 -> 0.725?
#   pairformer = only PairformerLayer's fused Transition(z) + APB._pair_bias runs the kernel
#   trans      = only the trans-only sites (MSA, Confidence, PairConditioning) run it
# Everything else takes the stock path, so the two arms partition the 272 + 4488 calls the full arm served.
set -u
ROOT=/home/ttuser/bzg/bzg-census-main64
TREE=$ROOT/tt-bio
OUT=$ROOT/out/diag_sites
PY=/home/ttuser/bzg/env/bin/python
GUARD=/home/ttuser/bzg/census/guard.sh
mkdir -p "$OUT"
log() { echo "$(date -u +%FT%TZ) $*"; }

log "waiting for diag_ln to release chip 16"
for _ in $(seq 1 120); do
    [ -s "$ROOT/out/diag_ln/DONE" ] && break
    [ -s "$ROOT/out/diag_ln/STOPPED" ] && { log "diag_ln STOPPED, stopping too"; exit 3; }
    sleep 30
done

for name in pairformer trans; do
    [ -s "$OUT/$name.json" ] && { log "skip $name: already done"; continue; }
    bash "$GUARD" >/dev/null 2>&1 || { log "STOP: guard tripped before $name"; echo "guard" > "$OUT/STOPPED"; exit 3; }
    mkdir -p "$ROOT/mcache/diagsite-$name" "$ROOT/tmp/diagsite-$name"
    flock "/tmp/bzg-chip-16.lock" taskset -c 16,48 \
        env "TT_BIO_LEVERS=+pair_trans_pb" PYTHONPATH="$TREE" \
        TT_VISIBLE_DEVICES=16 TT_BIO_LEASE_CARDS=16 TT_BIO_LEASE_HOLDER=worker:bzg-census-main64 \
        TT_METAL_CACHE="$ROOT/mcache/diagsite-$name" TMPDIR="$ROOT/tmp/diagsite-$name" \
        TT_BIO_CACHE=/home/ttuser/bzg/cache BOLTZ_CACHE=/home/ttuser/bzg/cache \
        OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 TORCH_NUM_THREADS=2 \
        timeout 3600 "$PY" "$TREE/perf/bzg_census_main64/diag_nomsa.py" --repo "$TREE" --arm "$name" \
        --batch 8 --sites "$name" --out "$OUT/$name.json" > "$OUT/$name.log" 2>&1
    log "$name rc=$? $(python3 -c "
import json
try:
    d=json.load(open('$OUT/$name.json'))
    print('sites', d.get('sites'), 'plddt_batched', d['batched_mean_plddt'],
          'per_fold', [round(f['plddt'],3) for f in d['batched']],
          'single', d['single'][0]['plddt'], 'ptpb', d['ptpb_total'])
except Exception as e:
    print('no json:', e)
")"
done
log "DIAG-SITES DONE"
date -u +%FT%TZ > "$OUT/DONE"
