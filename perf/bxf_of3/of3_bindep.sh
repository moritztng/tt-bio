#!/usr/bin/env bash
# bxf-of3: the batch-independence gate the batched serving path owes (orchestrator, 2026-12-19).
#
# Runs on the LAND tree (wk/bxf-of3-land, cut from today's main), with the atom stack armed, because
# that is the tree being proposed. Accuracy, not timing: no benchlock, no clock claim; the card is
# held for the whole run because an interrupted arm is a void arm, not a slow one.
#
# Usage: of3_bindep.sh <card> <fast|normal>
set -u
CARD=$1; MODE=$2
exec 9>/tmp/bxf-of3-bindep-$MODE.lock
flock -n 9 || { echo "another copy holds the $MODE bindep lane"; exit 0; }
LAND=/home/ttuser/.coworker/wt/bxf-of3-land
WT=/home/ttuser/.coworker/wt/bxf-of3
PY=/home/ttuser/tt-bio-dev/env/bin/python3
O=$WT/artifacts/bxf-of3/bindep1219; mkdir -p "$O"; L=$O/c$CARD-$MODE.log
export TT_VISIBLE_DEVICES=$CARD TT_BIO_LEASE_CARDS=$CARD TT_BIO_LEASE_HOLDER=worker:bxf-of3
export TT_METAL_CACHE=$LAND/.metal-cache-c$CARD PYTHONPATH=
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
export OF3_ATOM_PAD_NP=1 OF3_ATOM_BUCKET=8
cd "$LAND" || exit 3
f=""; [ "$MODE" = fast ] && f=--fast
echo "$(date -u +%FT%TZ) start card=$CARD mode=$MODE tree=$(git rev-parse --short HEAD) load=$(cut -d' ' -f1-3 /proc/loadavg)" >> "$L"
timeout 10800 "$PY" "$WT/perf/bxf_of3/batch_indep.py" --tree "$LAND" --data /home/ttuser/spd-data \
  --x 28VJ_512 \
  --mates1 9DBP_512,9HL2_512,9LLG_512,9LV4_512,9PCQ_512 \
  --mates2 9TH6_512,9TY2_512,9W3L_512,9W89_512,9LLG_512 \
  --unbucketed 9HL2_256 $f --out "$O/$MODE.json" >> "$L" 2>&1
rc=$?; echo "$(date -u +%FT%TZ) end rc=$rc $(tr -d '\n' < "$O/$MODE.json" 2>/dev/null | head -c 500)" >> "$L"
touch "$O/DONE-$MODE"
