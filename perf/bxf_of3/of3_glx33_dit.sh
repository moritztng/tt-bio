#!/usr/bin/env bash
# bxf-of3 on Galaxy .33: diffusion-step replay floor (trunk_devtime.py --diffusion) of the OF3-read levers armed in
# neither BH set (adaln_mod, atom_sdpa) on the new default sets, ABBA-ordered, after this chip's prefetch lane. Guarded.
# Usage: of3_glx33_dit.sh <chip> <fast|normal>
set -u
CHIP=$1 MODE=$2
B=/home/ttuser/bxf; WT=$B/bxf-of3; PY=/home/ttuser/bzg/env/bin/python3; GUARD=/home/ttuser/bzg/census/guard.sh
O=$WT/artifacts/bxf-of3/glx33dit; mkdir -p $O; L=$O/c$CHIP.log
export TT_VISIBLE_DEVICES=$CHIP TT_BIO_LEASE_CARDS=$CHIP TT_BIO_LEASE_HOLDER=worker:bxf-of3
export TT_BIO_CACHE=/home/ttuser/bzg/cache BOLTZ_CACHE=/home/ttuser/bzg/cache
export TT_METAL_CACHE=$WT/.metal-cache-c$CHIP PYTHONPATH=$WT OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 TT_BIO_TRACE_REGION_MB=192
until grep -q "PF LANE DONE\|STOP" $WT/artifacts/bxf-of3/glx33pf/c$CHIP.log 2>/dev/null; do sleep 20; done
F=""; [ $MODE = fast ] && F=--fast
cd $WT
echo "$(date -u +%FT%TZ) chip $CHIP $MODE tree $(git rev-parse --short HEAD)" >> $L
for arm in base lev lev base; do
  g=$(bash $GUARD 2>&1 | grep FOREIGN | grep -v "user=ttuser cwd=/home/ttuser/bxf/")
  [ -n "$g" ] && { echo "$(date -u +%FT%TZ) STOP foreign: $g" >> $L; exit 4; }
  [ $arm = lev ] && X=",+adaln_mod,+atom_sdpa" || X=""
  n=$(ls $O/c$CHIP-$arm-*.json 2>/dev/null | wc -l)
  echo "$(date -u +%FT%TZ) start $arm" >> $L
  TT_BIO_LEVERS="+of3_trunk_trace$X" timeout 900 $PY perf/bxf_of3/trunk_devtime.py $F --n 3 --diffusion \
     --out $O/c$CHIP-$arm-$n.json > $O/c$CHIP-$arm-$n.log 2>&1
  rc=$?; echo "$(date -u +%FT%TZ) end $arm rc=$rc $(tail -n 2 $O/c$CHIP-$arm-$n.log | tr '\n' ' ' | cut -c1-200)" >> $L
done
echo "$(date -u +%FT%TZ) DIT LANE DONE" >> $L
