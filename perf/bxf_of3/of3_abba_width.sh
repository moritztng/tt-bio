#!/usr/bin/env bash
# bxf-of3 on Galaxy .33: ABBA of the rate cell at width 1 vs width 6 over the SAME six targets.
#
# Today's width read compared legs from different processes under different load, and the width-1
# leg excluded 28VJ (the slowest target) while the width-6 group included it. This brackets it:
# A = width 1, B = width 6, same six targets, same chip, A B B A, two passes each (pass 1 read).
# Usage: of3_abba_width.sh <chip> <fast|normal>
set -u
CHIP=$1 MODE=$2
B=/home/ttuser/bxf; T=$B/bxf-of3; PY=/home/ttuser/bzg/env/bin/python3; GUARD=/home/ttuser/bzg/census/guard.sh
O=$T/artifacts/bxf-of3/abbaw; mkdir -p $O; L=$O/c$CHIP-$MODE.log
export TT_VISIBLE_DEVICES=$CHIP TT_BIO_LEASE_CARDS=$CHIP TT_BIO_LEASE_HOLDER=worker:bxf-of3
export TT_BIO_CACHE=/home/ttuser/bzg/cache BOLTZ_CACHE=/home/ttuser/bzg/cache
export TT_METAL_CACHE=$T/.metal-cache-c$CHIP PYTHONPATH=$T OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
export OF3_ATOM_BUCKET=8                       # graded PASS on s512 both modes; the batch needs it
IN=28VJ_512,9DBP_512,9HL2_512,9LLG_512,9LV4_512,9PCQ_512
F=""; [ $MODE = fast ] && F=--fast
foreign() { bash $GUARD 2>&1 | grep FOREIGN | grep -v "user=ttuser cwd=/home/ttuser/bxf/"; }
echo "$(date -u +%FT%TZ) chip $CHIP $MODE tree $(git -C $T rev-parse --short HEAD) start" >> $L
for leg in a1:1 b1:6 b2:6 a2:1; do
  tag=${leg%%:*}; w=${leg##*:}
  g=$(foreign); [ -n "$g" ] && { echo "$(date -u +%FT%TZ) STOP foreign: $g" >> $L; exit 4; }
  echo "$(date -u +%FT%TZ) start $tag width=$w load=$(cut -d' ' -f1-3 /proc/loadavg)" >> $L
  cd $T
  timeout 2700 $PY $T/perf/bxf_of3/rate.py --tree $T --data $B/spd-data $F --width $w --passes 2 \
    --samples 1 --inputs $IN --out $O/$MODE-$tag.json > $O/$MODE-$tag.out 2>&1
  rc=$?; echo "$(date -u +%FT%TZ) end $tag rc=$rc $(grep -h 'RATE' $O/$MODE-$tag.out | tail -1)" >> $L
done
echo "$(date -u +%FT%TZ) ABBA LANE DONE" >> $L
