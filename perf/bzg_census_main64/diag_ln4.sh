#!/bin/bash
# bzg-census-main64: what LN1P 1/2/3 share and LN1P=0 does not, now that fp32 CBs (sq32 0.726, ln3_sq32 0.725)
# and the E[z^2]-E[z]^2 cancellation (ln3 0.724) are both ruled out:
#   ln4        LN1P=4  -> E[z] from the row reduce instead of the ones-matmul (the mean is the suspect)
#   ln3_stock  LN1P=3, FAST_RSQRT=2 -> stock cb_eps add + rsqrt_tile instead of the SFPU rstd
#   ln4_stock  both
# Pass bar: mean pLDDT ~0.338 on the empty-MSA cfcb_512 fixture, with the reference's shift-to-shift spread.
set -u
ROOT=/home/ttuser/bzg/bzg-census-main64
TREE=$ROOT/tt-bio
OUT=$ROOT/out/diag_ln4
PY=/home/ttuser/bzg/env/bin/python
GUARD=/home/ttuser/bzg/census/guard.sh
mkdir -p "$OUT"
log() { echo "$(date -u +%FT%TZ) $*"; }

log "waiting for ztap to release chip 16"
for _ in $(seq 1 180); do
    [ -s "$ROOT/out/ztap/DONE" ] && break
    [ -s "$ROOT/out/ztap/STOPPED" ] && { log "diag_fix STOPPED, running anyway"; break; }
    sleep 30
done

# pick up LN1P=4 / FAST_RSQRT=2 only once ztap has released the tree
( cd "$TREE" && timeout 120 git fetch -q origin wk/bzg-census-main64 && git merge --ff-only -q FETCH_HEAD ) \
    || { log "STOP: could not fast-forward the tree"; echo "git" > "$OUT/STOPPED"; exit 4; }
log "tree at $(git -C "$TREE" rev-parse --short HEAD)"

for spec in "ln4:LN1P=4" "ln3_stock:LN1P=3,FAST_RSQRT=2" "ln4_stock:LN1P=4,FAST_RSQRT=2"; do
    name=${spec%%:*}; knobs=${spec#*:}
    [ -s "$OUT/$name.json" ] && { log "skip $name: already done"; continue; }
    bash "$GUARD" >/dev/null 2>&1 || { log "STOP: guard tripped before $name"; echo "guard" > "$OUT/STOPPED"; exit 3; }
    mkdir -p "$ROOT/mcache/diagln4-$name" "$ROOT/tmp/diagln4-$name"
    flock "/tmp/bzg-chip-16.lock" taskset -c 16,48 \
        env "TT_BIO_LEVERS=+pair_trans_pb" PYTHONPATH="$TREE" \
        TT_VISIBLE_DEVICES=16 TT_BIO_LEASE_CARDS=16 TT_BIO_LEASE_HOLDER=worker:bzg-census-main64 \
        TT_METAL_CACHE="$ROOT/mcache/diagln4-$name" TMPDIR="$ROOT/tmp/diagln4-$name" \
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
    if python3 -c "
import json,sys
d=json.load(open('$OUT/$name.json'))
sys.exit(0 if abs(d['batched_mean_plddt']-0.3386) < 0.03 else 1)" 2>/dev/null; then
        log "$name restores the reference pLDDT with one DRAM pass: root cause found"
        break
    fi
done
log "DIAG-LN4 DONE"
date -u +%FT%TZ > "$OUT/DONE"
