#!/usr/bin/env bash
# bxf-of3: the B ladder for the batch-vs-solo deviation (see of3_bladder.sh for why).
# Usage: of3_bindep_ladder.sh <card> <fast|normal>
set -u
CARD=$1; MODE=$2
exec 9>/tmp/bxf-of3-bindep-ladder.lock
flock -n 9 || { echo "another copy holds the ladder lane"; exit 0; }
LAND=/home/ttuser/.coworker/wt/bxf-of3-land
WT=/home/ttuser/.coworker/wt/bxf-of3
PY=/home/ttuser/tt-bio-dev/env/bin/python3
O=$WT/artifacts/bxf-of3/bindep1219; mkdir -p "$O"; L=$O/ladder-c$CARD-$MODE.log
export TT_VISIBLE_DEVICES=$CARD TT_BIO_LEASE_CARDS=$CARD TT_BIO_LEASE_HOLDER=worker:bxf-of3
export TT_METAL_CACHE=$LAND/.metal-cache-c$CARD PYTHONPATH=
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
export OF3_ATOM_PAD_NP=1 OF3_ATOM_BUCKET=8
cd "$LAND" || exit 3
f=""; [ "$MODE" = fast ] && f=--fast
echo "$(date -u +%FT%TZ) start ladder card=$CARD mode=$MODE tree=$(git rev-parse --short HEAD)" >> "$L"
timeout 7200 "$PY" "$WT/perf/bxf_of3/batch_indep.py" --tree "$LAND" --data /home/ttuser/spd-data \
  --x 28VJ_512 --mates1 9DBP_512 --mates2 9DBP_512,9HL2_512 \
  --unbucketed 9HL2_256 $f --out "$O/ladder-$MODE.json" >> "$L" 2>&1
rc=$?; echo "$(date -u +%FT%TZ) end ladder rc=$rc $(tr -d '\n' < "$O/ladder-$MODE.json" 2>/dev/null | head -c 500)" >> "$L"
touch "$O/DONE-ladder-$MODE"
