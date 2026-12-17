#!/bin/bash
# bzg-census-main64: verify the SFPU-init fix in pair_trans_pb's one-pass LayerNorm path.
#   R  = ztap8 --mode replay: call 0's real saved tensors in a clean process, LN1P=2 as the FIRST
#        launch.  Was |out| 7,634,944 / rel64 14646 before the fix; must read |out| ~135 / rel64 ~0.003.
#   F  = the empty-MSA cfcb_512 fixture with +pair_trans_pb, the arm that read mean pLDDT 0.73
#        against the no-lever reference 0.3386.  This is the real bar.
# Both on chip 11, fresh metal cache (the kernel source changed), guard before each.
set -u
ROOT=/home/ttuser/bzg/bzg-census-main64
TREE=$ROOT/tt-bio
OUT=$ROOT/out/fix_verify
PY=/home/ttuser/bzg/env/bin/python
GUARD=/home/ttuser/bzg/census/guard.sh
CHIP=11
mkdir -p "$OUT"
log() { echo "$(date -u +%FT%TZ) $*"; }

run() {  # run <name> <levers> <cmd...>
    local name=$1; shift
    local lv=$1; shift
    bash "$GUARD" >/dev/null 2>&1 || { log "STOP: guard tripped before $name"; echo guard > "$OUT/STOPPED"; exit 3; }
    mkdir -p "$ROOT/mcache/fixv-$name" "$ROOT/tmp/fixv-$name"
    flock "/tmp/bzg-chip-$CHIP.lock" taskset -c $CHIP,43 \
        env "TT_BIO_LEVERS=$lv" PYTHONPATH="$TREE" \
        TT_VISIBLE_DEVICES=$CHIP TT_BIO_LEASE_CARDS=$CHIP TT_BIO_LEASE_HOLDER=worker:bzg-census-main64 \
        TT_METAL_CACHE="$ROOT/mcache/fixv-$name" TMPDIR="$ROOT/tmp/fixv-$name" \
        TT_BIO_CACHE=/home/ttuser/bzg/cache BOLTZ_CACHE=/home/ttuser/bzg/cache \
        OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 TORCH_NUM_THREADS=2 \
        timeout 3600 "$PY" "$@" > "$OUT/$name.log" 2>&1
    log "$name rc=$?"
}

log "R: clean-process replay of call 0 (LN1P=2 first launch)"
run replay +pair_trans_pb "$TREE/perf/bzg_census_main64/ztap8.py" --repo "$TREE" --mode replay \
    --save "$ROOT/out/ztap8/call0.pt" --out "$OUT/replay.json"
log "R rows:"; grep -E '"arm"|rel64|absmax' "$OUT/replay.json" 2>/dev/null | head -40

log "F: empty-MSA cfcb_512 fixture, +pair_trans_pb"
run fold +pair_trans_pb "$TREE/perf/bzg_census_main64/diag_nomsa.py" --repo "$TREE" --arm ptpb \
    --batch 8 --out "$OUT/fold.json"
python3 - <<'PY'
import json
try:
    d = json.load(open('/home/ttuser/bzg/bzg-census-main64/out/fix_verify/fold.json'))
    print('FOLD plddt_batched', d['batched_mean_plddt'], 'fold0', d['batched'][0]['plddt'],
          'single', d['single'][0]['plddt'], 'ptpb_calls', d['ptpb_total'])
except Exception as e:
    print('FOLD no json:', e)
PY
date -u +%FT%TZ > "$OUT/DONE"
log "FIX VERIFY DONE"
