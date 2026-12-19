#!/usr/bin/env bash
# bxf-of3 on Galaxy .33: RE-READ the trunk + diffusion device floor on the SHIPPED sets.
# The floor in the state doc was taken at a warm fold of 8.28/6.54 s, before the new Blackhole sets landed
# (the cell is now ~5.35 normal / ~5.04 fast), so it can no longer say how much of the cell is device math.
# A blocking trace replay dispatches nothing from the host, so its wall is the card's own time, and host
# load on a 32-chip Galaxy barely touches it. --diffusion adds the per-step replay floor of the ~199
# sampler steps. Chains behind this chip's screen-2 lane so it never competes with a timing arm.
# Usage: of3_glx33_floor.sh <chip> <fast|normal>
set -u
CHIP=$1 MODE=$2
WT=/home/ttuser/bxf/bxf-of3; PY=/home/ttuser/bzg/env/bin/python3; GUARD=/home/ttuser/bzg/census/guard.sh
O=$WT/artifacts/bxf-of3/glx33floor; mkdir -p $O; L=$O/c$CHIP.log
export TT_VISIBLE_DEVICES=$CHIP TT_BIO_LEASE_CARDS=$CHIP TT_BIO_LEASE_HOLDER=worker:bxf-of3
export TT_BIO_CACHE=/home/ttuser/bzg/cache BOLTZ_CACHE=/home/ttuser/bzg/cache
export TT_METAL_CACHE=$WT/.metal-cache-c$CHIP PYTHONPATH=$WT OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
export TT_BIO_LEVERS=+of3_trunk_trace TT_BIO_TRACE_REGION_MB=192
F=""; [ "$MODE" = fast ] && F=--fast
cd $WT
for i in $(seq 240); do
  grep -q "SCR LANE DONE\|STOP" $WT/artifacts/bxf-of3/glx33scr2/c$CHIP.log 2>/dev/null && break
  sleep 30
done
echo "$(date -u +%FT%TZ) chip $CHIP $MODE floor start tree $(git rev-parse --short HEAD) (screen2 wait i=$i)" >> $L
g=$(bash $GUARD 2>&1 | grep FOREIGN | grep -v "user=ttuser cwd=/home/ttuser/bxf/")
[ -n "$g" ] && { echo "$(date -u +%FT%TZ) STOP foreign: $g" >> $L; exit 4; }
timeout 3600 $PY perf/bxf_of3/trunk_devtime.py $F --diffusion --out $O/c$CHIP-$MODE.json > $O/c$CHIP-$MODE.log 2>&1
rc=$?; echo "$(date -u +%FT%TZ) FLOOR DONE rc=$rc $(tail -n 3 $O/c$CHIP-$MODE.log | tr '\n' ' ' | cut -c1-200)" >> $L
