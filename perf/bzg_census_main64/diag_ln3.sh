#!/bin/bash
# bzg-census-main64: the fix. LN1P=3 keeps the single DRAM pass and the batched affine but takes the variance
# from the centered values (rsqrt(mean(xc^2))), so there is no E[z^2]-E[z]^2 cancellation at any |mu|/std.
# Pass bar: mean pLDDT ~0.338 on the empty-MSA cfcb_512 fixture, with the reference's shift-to-shift spread.
set -u
ROOT=/home/ttuser/bzg/bzg-census-main64
TREE=$ROOT/tt-bio
OUT=$ROOT/out/diag_ln3
PY=/home/ttuser/bzg/env/bin/python
GUARD=/home/ttuser/bzg/census/guard.sh
mkdir -p "$OUT"
log() { echo "$(date -u +%FT%TZ) $*"; }

log "waiting for diag_fix to release chip 16"
for _ in $(seq 1 180); do
    [ -s "$ROOT/out/diag_fix/DONE" ] && break
    [ -s "$ROOT/out/diag_fix/STOPPED" ] && { log "diag_fix STOPPED, running anyway"; break; }
    sleep 30
done

for spec in "ln3:LN1P=3" "ln3_sq32:LN1P=3,SQ_BF16=0,ALL_BF16=0"; do
    name=${spec%%:*}; knobs=${spec#*:}
    [ -s "$OUT/$name.json" ] && { log "skip $name: already done"; continue; }
    bash "$GUARD" >/dev/null 2>&1 || { log "STOP: guard tripped before $name"; echo "guard" > "$OUT/STOPPED"; exit 3; }
    mkdir -p "$ROOT/mcache/diagln3-$name" "$ROOT/tmp/diagln3-$name"
    flock "/tmp/bzg-chip-16.lock" taskset -c 16,48 \
        env "TT_BIO_LEVERS=+pair_trans_pb" PYTHONPATH="$TREE" \
        TT_VISIBLE_DEVICES=16 TT_BIO_LEASE_CARDS=16 TT_BIO_LEASE_HOLDER=worker:bzg-census-main64 \
        TT_METAL_CACHE="$ROOT/mcache/diagln3-$name" TMPDIR="$ROOT/tmp/diagln3-$name" \
        TT_BIO_CACHE=/home/ttuser/bzg/cache BOLTZ_CACHE=/home/ttuser/bzg/cache \
        OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 TORCH_NUM_THREADS=2 \
        timeout 3600 "$PY" "$TREE/perf/bzg_census_main64/diag_nomsa.py" --repo "$TREE" --arm "$name" \
        --batch 8 --set "$knobs" --out "$OUT/$name.json" > "$OUT/$name.log" 2>&1
    log "$name rc=$? $(python3 -c "
import json
try:
    d=json.load(open('$OUT/$name.json'))
    print('knobs', d.get('knob_overrides'), 'plddt_batched', d['batched_mean_plddt'],
          'per_fold', [round(f['plddt'],3) for f in d['batched']],
          'single', d['single'][0]['plddt'], 'ptpb', d['ptpb_total'])
except Exception as e:
    print('no json:', e)
")"
    if [ "$name" = ln3 ] && python3 -c "
import json,sys
d=json.load(open('$OUT/ln3.json'))
sys.exit(0 if abs(d['batched_mean_plddt']-0.3386) < 0.02 else 1)" 2>/dev/null; then
        log "LN1P=3 restores the reference pLDDT with one DRAM pass: this is the fix"
        break
    fi
done
log "DIAG-LN3 DONE"
date -u +%FT%TZ > "$OUT/DONE"
