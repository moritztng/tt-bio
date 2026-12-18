#!/usr/bin/env bash
# bxf-of3 on Galaxy .33: one-process ABBA of the OpenFold3 host prefetch (rate.py --abba: warm, serial, prefetch,
# prefetch, serial; per-job atom digests) on the prefetch tree, after this chip's grade lane. Guarded every 30 s.
# Usage: of3_glx33_pf.sh <chip> <fast|normal>
set -u
CHIP=$1 MODE=$2
B=/home/ttuser/bxf; PFT=$B/bxf-of3-pf; PY=/home/ttuser/bzg/env/bin/python3; GUARD=/home/ttuser/bzg/census/guard.sh
O=$B/bxf-of3/artifacts/bxf-of3/glx33pf; mkdir -p $O; L=$O/c$CHIP.log
export TT_VISIBLE_DEVICES=$CHIP TT_BIO_LEASE_CARDS=$CHIP TT_BIO_LEASE_HOLDER=worker:bxf-of3
export TT_BIO_CACHE=/home/ttuser/bzg/cache BOLTZ_CACHE=/home/ttuser/bzg/cache
export TT_METAL_CACHE=$B/bxf-of3/.metal-cache-c$CHIP PYTHONPATH=$PFT OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
until grep -q "GRADE LANE DONE\|STOP" $B/bxf-of3/artifacts/bxf-of3/glx33grade/c$CHIP.log 2>/dev/null; do sleep 30; done
foreign() { bash $GUARD 2>&1 | grep FOREIGN | grep -v "user=ttuser cwd=/home/ttuser/bxf/"; }
g=$(foreign); [ -n "$g" ] && { echo "$(date -u +%FT%TZ) STOP foreign: $g" >> $L; exit 4; }
F=""; [ $MODE = fast ] && F=--fast
echo "$(date -u +%FT%TZ) chip $CHIP $MODE pf tree $(git -C $PFT rev-parse --short HEAD) start" >> $L
cd $PFT
timeout 2400 $PY $PFT/perf/bxf_of3/rate.py --tree $PFT --data $B/spd-data --abba $F \
  --inputs 9TH6_512,9W89_512,9W8A_512,9TY2_512,9W3L_512,9LV4_512 --out $O/c$CHIP-$MODE.json > $O/c$CHIP-$MODE.out 2>&1 &
R=$!
while kill -0 $R 2>/dev/null; do
  g=$(foreign); [ -n "$g" ] && { kill -INT $R; echo "$(date -u +%FT%TZ) STOP foreign: $g" >> $L; exit 4; }
  sleep 30
done
wait $R; rc=$?
echo "$(date -u +%FT%TZ) end rc=$rc $(grep ABBA $O/c$CHIP-$MODE.out)" >> $L
echo "$(date -u +%FT%TZ) PF LANE DONE" >> $L
