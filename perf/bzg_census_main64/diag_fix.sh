#!/bin/bash
# bzg-census-main64: LN1P=0 restores the empty-MSA pLDDT, but LN1P=0 also forces ALL_BF16 off
# (pair_trans_pb.py: all_bf16 = ALL_BF16 if ln1p != 0 else 0), so that arm changed two things at once.
# Separate them while KEEPING the one-pass rstd (the thing that saves the DRAM pass):
#   sq32     = SQ_BF16=0, ALL_BF16=0  -> cb_tmp in fp32 (tmp_dt is bf16 whenever either knob is 1)
#   bf16only = SQ_BF16=1, ALL_BF16=0  -> cb_tmp still bf16, the other intermediate CBs fp32
# If sq32 reads ~0.33 the root cause is a bf16 one-pass variance accumulator, and the fix costs L1, not DRAM.
set -u
ROOT=/home/ttuser/bzg/bzg-census-main64
TREE=$ROOT/tt-bio
OUT=$ROOT/out/diag_fix
PY=/home/ttuser/bzg/env/bin/python
GUARD=/home/ttuser/bzg/census/guard.sh
mkdir -p "$OUT"
log() { echo "$(date -u +%FT%TZ) $*"; }

log "waiting for diag_sites to release chip 16"
for _ in $(seq 1 120); do
    [ -s "$ROOT/out/diag_sites/DONE" ] && break
    [ -s "$ROOT/out/diag_sites/STOPPED" ] && { log "diag_sites STOPPED, running anyway"; break; }
    sleep 30
done

for spec in "sq32:SQ_BF16=0,ALL_BF16=0" "bf16only:SQ_BF16=1,ALL_BF16=0"; do
    name=${spec%%:*}; knobs=${spec#*:}
    [ -s "$OUT/$name.json" ] && { log "skip $name: already done"; continue; }
    bash "$GUARD" >/dev/null 2>&1 || { log "STOP: guard tripped before $name"; echo "guard" > "$OUT/STOPPED"; exit 3; }
    mkdir -p "$ROOT/mcache/diagfix-$name" "$ROOT/tmp/diagfix-$name"
    flock "/tmp/bzg-chip-16.lock" taskset -c 16,48 \
        env "TT_BIO_LEVERS=+pair_trans_pb" PYTHONPATH="$TREE" \
        TT_VISIBLE_DEVICES=16 TT_BIO_LEASE_CARDS=16 TT_BIO_LEASE_HOLDER=worker:bzg-census-main64 \
        TT_METAL_CACHE="$ROOT/mcache/diagfix-$name" TMPDIR="$ROOT/tmp/diagfix-$name" \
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
    if [ "$name" = sq32 ] && python3 -c "
import json,sys
d=json.load(open('$OUT/sq32.json'))
sys.exit(0 if abs(d['batched_mean_plddt']-0.3386) < 0.02 else 1)" 2>/dev/null; then
        log "sq32 restores it: a bf16 one-pass variance accumulator is the root cause, stopping here"
        break
    fi
done
log "DIAG-FIX DONE"
date -u +%FT%TZ > "$OUT/DONE"
