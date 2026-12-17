#!/bin/bash
# bzg-census-main64: resolve the empty-MSA pLDDT split (arm A 0.34 vs +pair_trans_pb 0.73) on chip 16,
# after phase3b has released the chip. Four arms, same fixture, same tree, per-fold pLDDT/pTM/digest:
#   unset = the model's own graded set (what ABBA arm A runs)
#   ctl   = the same set, but TT_BIO_LEVERS present (isolates an env-presence effect)
#   ptpb  = graded set + pair_trans_pb (ABBA arm B)
#   none  = no levers at all (closest on-device reference)
set -u
ROOT=/home/ttuser/bzg/bzg-census-main64
TREE=$ROOT/tt-bio
OUT=$ROOT/out/diag_nomsa
PY=/home/ttuser/bzg/env/bin/python
GUARD=/home/ttuser/bzg/census/guard.sh
mkdir -p "$OUT"
log() { echo "$(date -u +%FT%TZ) $*"; }

log "waiting for the phase3b ABBA to release chip 16"
for _ in $(seq 1 360); do
    [ -s "$ROOT/out/grade_ptpb1/ALL_DONE" ] && break
    [ -s "$ROOT/out/grade_ptpb1/STOPPED" ] && { log "phase3b STOPPED, running anyway"; break; }
    sleep 30
done
log "chip 16 free (ALL_DONE=$([ -s "$ROOT/out/grade_ptpb1/ALL_DONE" ] && echo 1 || echo 0))"

for spec in "unset:" "ptpb:+pair_trans_pb" "ctl:+pair_trans_pb-pair_trans_pb" "none:none"; do
    name=${spec%%:*}; lv=${spec#*:}
    [ -s "$OUT/$name.json" ] && { log "skip $name: already done"; continue; }
    bash "$GUARD" >/dev/null 2>&1 || { log "STOP: guard tripped before $name"; echo "guard" > "$OUT/STOPPED"; exit 3; }
    mkdir -p "$ROOT/mcache/diag-$name" "$ROOT/tmp/diag-$name"
    if [ -z "$lv" ]; then LV=(env -u TT_BIO_LEVERS); else LV=(env "TT_BIO_LEVERS=$lv"); fi
    flock "/tmp/bzg-chip-16.lock" taskset -c 16,48 \
        "${LV[@]}" PYTHONPATH="$TREE" TT_VISIBLE_DEVICES=16 TT_BIO_LEASE_CARDS=16 \
        TT_BIO_LEASE_HOLDER=worker:bzg-census-main64 \
        TT_METAL_CACHE="$ROOT/mcache/diag-$name" TMPDIR="$ROOT/tmp/diag-$name" \
        TT_BIO_CACHE=/home/ttuser/bzg/cache BOLTZ_CACHE=/home/ttuser/bzg/cache \
        OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 TORCH_NUM_THREADS=2 \
        timeout 3600 "$PY" "$ROOT/diag_nomsa.py" --repo "$TREE" --arm "$name" --batch 8 \
        --out "$OUT/$name.json" > "$OUT/$name.log" 2>&1
    log "$name rc=$? $(python3 -c "
import json,sys
try:
    d=json.load(open('$OUT/$name.json'))
    print('plddt_batched', d['batched_mean_plddt'], 'fold0', d['batched'][0]['plddt'],
          'single', d['single'][0]['plddt'], 'single==batched', d['single_matches_batched'],
          'ptpb', d['ptpb_total'])
except Exception as e:
    print('no json:', e)
")"
done
log "DIAG DONE"
date -u +%FT%TZ > "$OUT/DONE"
