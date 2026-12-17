#!/bin/bash
# bzg-census-main64: LN1P=1 (1-pass rstd + fused in-DST affine) shares rstd_1p_fast and the VectorMode::C SFPU
# rstd with LN1P=2/3 but uses a DIFFERENT affine. With LN1P=3 (same affine, different variance) already failing,
# this separates the two halves of the one-pass path:
#   LN1P=1 passes -> the defect is in the 4-stage batched affine
#   LN1P=1 fails   -> the defect is in what 1/2/3 all share and LN1P=0 does not: the VectorMode::C rstd itself
set -u
ROOT=/home/ttuser/bzg/bzg-census-main64
TREE=$ROOT/tt-bio
OUT=$ROOT/out/diag_ln1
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

for spec in "ln1:LN1P=1" "ln1_fp32:LN1P=1,SQ_BF16=0,ALL_BF16=0"; do
    name=${spec%%:*}; knobs=${spec#*:}
    [ -s "$OUT/$name.json" ] && { log "skip $name: already done"; continue; }
    bash "$GUARD" >/dev/null 2>&1 || { log "STOP: guard tripped before $name"; echo "guard" > "$OUT/STOPPED"; exit 3; }
    mkdir -p "$ROOT/mcache/diagln1-$name" "$ROOT/tmp/diagln1-$name"
    flock "/tmp/bzg-chip-16.lock" taskset -c 16,48 \
        env "TT_BIO_LEVERS=+pair_trans_pb" PYTHONPATH="$TREE" \
        TT_VISIBLE_DEVICES=16 TT_BIO_LEASE_CARDS=16 TT_BIO_LEASE_HOLDER=worker:bzg-census-main64 \
        TT_METAL_CACHE="$ROOT/mcache/diagln1-$name" TMPDIR="$ROOT/tmp/diagln1-$name" \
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
    if [ "$name" = ln1 ] && python3 -c "
import json,sys
d=json.load(open('$OUT/ln1.json'))
sys.exit(0 if abs(d['batched_mean_plddt']-0.3386) < 0.02 else 1)" 2>/dev/null; then
        log "LN1P=1 restores it: the defect is in the 4-stage batched affine, not the one-pass rstd"
        break
    fi
done
log "DIAG-LN1 DONE"
date -u +%FT%TZ > "$OUT/DONE"
