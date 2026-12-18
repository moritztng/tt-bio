#!/usr/bin/env bash
# bxf-of3 on Galaxy .33: batch-vs-single parity on two REAL, DIFFERENT targets.
#
# Run here rather than on qb2 because qb2 has no card for me before 20:33Z (chips 0,1 held by
# flx4-referee, 3 clock-guard, 2 booked), and this read gates everything else: if a target
# folded in a batch does not come back as the target folded alone, the width win does not ship.
# Accuracy, not timing, so a loaded box is fine; no benchlock, no clock claim.
#
# Usage: of3_glx33_bparity.sh <chip> <fast|normal>
set -u
CHIP=$1; MODE=$2
WT=/home/ttuser/bxf/bxf-of3
PY=/home/ttuser/bzg/env/bin/python3
GUARD=/home/ttuser/bzg/census/guard.sh
DATA=/home/ttuser/bxf/spd-data
O=$WT/artifacts/bxf-of3/bparity33; mkdir -p $O; L=$O/c$CHIP-$MODE.log
export TT_VISIBLE_DEVICES=$CHIP TT_BIO_LEASE_CARDS=$CHIP TT_BIO_LEASE_HOLDER=worker:bxf-of3
export TT_BIO_CACHE=/home/ttuser/bzg/cache BOLTZ_CACHE=/home/ttuser/bzg/cache
export TT_METAL_CACHE=$WT/.metal-cache-c$CHIP PYTHONPATH=$WT
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
cd $WT
echo "$(date -u +%FT%TZ) start chip=$CHIP mode=$MODE tree=$(git rev-parse --short HEAD) load=$(cut -d' ' -f1-3 /proc/loadavg)" >> $L
g=$(bash $GUARD 2>&1 | grep FOREIGN | grep -v "user=ttuser cwd=/home/ttuser/bxf/")
[ -n "$g" ] && { echo "$(date -u +%FT%TZ) STOP foreign: $g" >> $L; exit 4; }
FASTARG=""; [ "$MODE" = fast ] && FASTARG="--fast"
timeout 7200 $PY perf/bxf_of3/batch_parity.py --tree $WT --data $DATA \
    --a 9HL2_512 --b 28VJ_512 $FASTARG --out $O/$MODE.json >> $L 2>&1
rc=$?
echo "$(date -u +%FT%TZ) end rc=$rc $(tr -d '\n' < $O/$MODE.json 2>/dev/null | head -c 400)" >> $L
touch $O/DONE-$MODE
