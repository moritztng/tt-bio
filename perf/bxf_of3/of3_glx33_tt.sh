#!/usr/bin/env bash
# bxf-of3 on Galaxy .33: page cell (512-aa cdk2x2, warm median of 4, in-fold AICLK, 160 W) of the new default sets with and
# without the bit-exact Pairformer replay (of3_trunk_trace). The new trunk sits ~0.7 s above its replay floor (tl14).
# ABBA processes, same trace region in every leg, after this chip's grade lane. Guarded between legs.
# Usage: of3_glx33_tt.sh <chip> <fast|normal>
set -u
CHIP=$1 MODE=$2
WT=/home/ttuser/bxf/bxf-of3; PY=/home/ttuser/bzg/env/bin/python3; GUARD=/home/ttuser/bzg/census/guard.sh
O=$WT/artifacts/bxf-of3/glx33tt; mkdir -p $O; L=$O/c$CHIP.log
export TT_VISIBLE_DEVICES=$CHIP TT_BIO_LEASE_CARDS=$CHIP TT_BIO_LEASE_HOLDER=worker:bxf-of3
export TT_BIO_CACHE=/home/ttuser/bzg/cache BOLTZ_CACHE=/home/ttuser/bzg/cache
export TT_METAL_CACHE=$WT/.metal-cache-c$CHIP PYTHONPATH=$WT OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 TT_BIO_TRACE_REGION_MB=192
until grep -q "GRADE LANE DONE\|STOP" $WT/artifacts/bxf-of3/glx33grade/c$CHIP.log 2>/dev/null; do sleep 30; done
F=""; [ $MODE = fast ] && F=--fast
cd $WT
echo "$(date -u +%FT%TZ) chip $CHIP $MODE tree $(git rev-parse --short HEAD)" >> $L
for leg in base1 tt1 tt2 base2; do
  g=$(bash $GUARD 2>&1 | grep FOREIGN | grep -v "user=ttuser cwd=/home/ttuser/bxf/")
  [ -n "$g" ] && { echo "$(date -u +%FT%TZ) STOP foreign: $g" >> $L; exit 4; }
  case $leg in tt*) LV="+of3_trunk_trace";; *) LV="";; esac
  tag=${MODE:0:1}_${leg}_c$CHIP
  echo "$(date -u +%FT%TZ) start $tag" >> $L
  TT_BIO_LEVERS="$LV" timeout 1500 $PY perf/bxf_of3/hostprof.py --tree $WT --repeat 4 $F --label $tag \
      --out $O/$tag.json > $O/$tag.log 2>&1
  rc=$?; echo "$(date -u +%FT%TZ) end $tag rc=$rc $(grep -h MEDIAN $O/$tag.log | cut -c1-160) $(grep -ch 'captured\|capture refused' $O/$tag.log)" >> $L
done
echo "$(date -u +%FT%TZ) TT LANE DONE" >> $L
