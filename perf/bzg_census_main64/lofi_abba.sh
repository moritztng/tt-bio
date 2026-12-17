#!/bin/bash
# bzg-census-main64: the LoFi ABBA phase3b skipped because its gate grepped "VERDICT BH: PASS" while
# grade.py writes "### VERDICT blackhole: PASS". The pooled 8-seed grade passes LoFi, so run it on chip 16
# as soon as the empty-MSA diagnostic releases the chip.
set -u
ROOT=/home/ttuser/bzg/bzg-census-main64
TREE=$ROOT/tt-bio
RUN=$ROOT/out/grade_ptpb1
PY=/home/ttuser/bzg/env/bin/python
GUARD=/home/ttuser/bzg/census/guard.sh
export TT_BIO_CACHE=/home/ttuser/bzg/cache BOLTZ_CACHE=/home/ttuser/bzg/cache
cd "$TREE" || exit 1
log() { echo "$(date -u +%FT%TZ) $*"; }

log "waiting for the empty-MSA diagnostic to release chip 16"
for _ in $(seq 1 120); do
    [ -s "$ROOT/out/diag_nomsa/DONE" ] && break
    [ -s "$ROOT/out/diag_nomsa/STOPPED" ] && { log "diag STOPPED, running anyway"; break; }
    sleep 30
done
log "chip 16 free (DIAG DONE=$([ -s "$ROOT/out/diag_nomsa/DONE" ] && echo 1 || echo 0))"

grep -q "VERDICT blackhole: PASS" "$ROOT/out/grade_ptpb2/grade_lofi_pooled.md" || {
    log "pooled LoFi grade is not PASS, not running its ABBA"; exit 3; }
bash "$GUARD" || { log "NOT LAUNCHING: guard failed"; exit 3; }

[ -s "$RUN/abba_ptpb_lofi.done" ] && { log "already done"; exit 0; }
log "ABBA ptpb_lofi on chip 16 (max-load 24, quiet-wait 300)"
"$PY" perf/bzg_census_main64/abba_b8.py \
    --mode abba --repo-a "$TREE" --repo-b "$TREE" \
    --chip 16 --cores 16,48 --batch 8 --pairs 4 \
    --max-load 24 --quiet-wait 300 --guard "$GUARD" \
    --levers "+pair_trans_pb+pair_trans_pb_lofi" --out "$RUN/abba_ptpb_lofi.json" \
    > "$RUN/abba_ptpb_lofi.log" 2>&1 \
    && date -u +%FT%TZ > "$RUN/abba_ptpb_lofi.done"
log "ABBA ptpb_lofi done=$([ -s "$RUN/abba_ptpb_lofi.done" ] && echo 1 || echo 0) median=$(python3 -c "
import json
try: print(json.load(open('$RUN/abba_ptpb_lofi.json'))['paired_delta_median_s_per_fold'])
except Exception as e: print('no json:', e)")"
