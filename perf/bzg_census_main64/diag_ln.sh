#!/bin/bash
# bzg-census-main64: pair_trans_pb moves the empty-MSA cfcb_512 fold's pLDDT 0.338 -> 0.725 while
# TT_BIO_LEVERS=none and the graded set both read 0.338. Test the one-pass-rstd hypothesis by turning the
# kernel's own numerics knobs back to their safe settings, one at a time, same fixture and chip as diag.sh.
#   ln2p    = LN1P=0            (2-pass LayerNorm variance, the prime suspect)
#   rsqrt0  = FAST_RSQRT=0      (23-bit SQRT body instead of the 10-bit approx + 1 Newton step)
#   safe    = LN1P=0,FAST_RSQRT=0
# Target to restore: 0.3386 (graded set) / 0.3383 (TT_BIO_LEVERS=none).
set -u
ROOT=/home/ttuser/bzg/bzg-census-main64
TREE=$ROOT/tt-bio
OUT=$ROOT/out/diag_ln
PY=/home/ttuser/bzg/env/bin/python
GUARD=/home/ttuser/bzg/census/guard.sh
mkdir -p "$OUT"
log() { echo "$(date -u +%FT%TZ) $*"; }

for spec in "ln2p:LN1P=0" "rsqrt0:FAST_RSQRT=0" "safe:LN1P=0,FAST_RSQRT=0"; do
    name=${spec%%:*}; knobs=${spec#*:}
    [ -s "$OUT/$name.json" ] && { log "skip $name: already done"; continue; }
    bash "$GUARD" >/dev/null 2>&1 || { log "STOP: guard tripped before $name"; echo "guard" > "$OUT/STOPPED"; exit 3; }
    mkdir -p "$ROOT/mcache/diagln-$name" "$ROOT/tmp/diagln-$name"
    flock "/tmp/bzg-chip-16.lock" taskset -c 16,48 \
        env "TT_BIO_LEVERS=+pair_trans_pb" PYTHONPATH="$TREE" \
        TT_VISIBLE_DEVICES=16 TT_BIO_LEASE_CARDS=16 TT_BIO_LEASE_HOLDER=worker:bzg-census-main64 \
        TT_METAL_CACHE="$ROOT/mcache/diagln-$name" TMPDIR="$ROOT/tmp/diagln-$name" \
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
    # ln2p restoring ~0.338 settles it; no need to burn the chip on the other two.
    if [ "$name" = ln2p ] && python3 -c "
import json,sys
d=json.load(open('$OUT/ln2p.json'))
sys.exit(0 if abs(d['batched_mean_plddt']-0.3386) < 0.02 else 1)" 2>/dev/null; then
        log "ln2p restores the no-lever pLDDT: one-pass rstd is the mechanism, stopping here"
        break
    fi
done
log "DIAG-LN DONE"
date -u +%FT%TZ > "$OUT/DONE"
