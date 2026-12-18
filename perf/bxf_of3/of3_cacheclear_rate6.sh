#!/usr/bin/env bash
# bxf-of3 on .33: the whole six-target served rate cell with the ttnn program cache CLEARED (as
# shipped) and HELD, A/B/B/A in one lane. This is the rate-cell number the 1.5x bar is read on, and
# the ceiling of the signature/bucket fix. Held legs may fold wrong (tt-metal #45821): pLDDT printed.
# Usage: of3_cacheclear_rate6.sh <chip> <fast|normal>
set -u
CHIP=$1 MODE=$2
B=/home/ttuser/bxf; T=$B/bxf-of3; PY=/home/ttuser/bzg/env/bin/python3
O=$T/artifacts/bxf-of3/cache6; mkdir -p $O; L=$O/c$CHIP-$MODE.log
export TT_VISIBLE_DEVICES=$CHIP TT_BIO_LEASE_CARDS=$CHIP TT_BIO_LEASE_HOLDER=worker:bxf-of3
export TT_BIO_CACHE=/home/ttuser/bzg/cache BOLTZ_CACHE=/home/ttuser/bzg/cache
export TT_METAL_CACHE=$T/.metal-cache-c$CHIP PYTHONPATH=$T OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
F=""; [ $MODE = fast ] && F=--fast
IN=28VJ_512,9DBP_512,9HL2_512,9LLG_512,9LV4_512,9PCQ_512
cd $T
for leg in a1: b1:--no-cache-clear b2:--no-cache-clear a2:; do
  tag=${leg%%:*}; flag=${leg##*:}
  echo "$(date -u +%FT%TZ) start $tag [$flag] load=$(cut -d' ' -f1-3 /proc/loadavg)" >> $L
  timeout 2700 $PY $T/perf/bxf_of3/served_timeline.py --tree $T --data $B/spd-data $F --samples 1 \
    $flag --inputs $IN --out $O/$MODE-$tag.json > $O/$MODE-$tag.out 2>&1
  rc=$?
  echo "$(date -u +%FT%TZ) end $tag rc=$rc folds=$(grep -c '^\[stl\] p1' $O/$MODE-$tag.out)" >> $L
done
echo "$(date -u +%FT%TZ) CACHE6 LANE DONE" >> $L
