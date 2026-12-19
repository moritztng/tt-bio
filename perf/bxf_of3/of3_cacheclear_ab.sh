#!/usr/bin/env bash
# bxf-of3 on .33: what `program_cache_for`'s clear costs a served queue. Two distinct targets in ONE
# process, A = as shipped (cache cleared whenever the shape signature changes), B = cache held.
# B may fold wrong (ttnn 0.68.0 hash collision, tt-metal #45821), so pLDDT is printed per fold.
# Usage: of3_cacheclear_ab.sh <chip> <fast|normal>
set -u
CHIP=$1 MODE=$2
B=/home/ttuser/bxf; T=$B/bxf-of3; PY=/home/ttuser/bzg/env/bin/python3
O=$T/artifacts/bxf-of3/cacheab; mkdir -p $O; L=$O/c$CHIP-$MODE.log
export TT_VISIBLE_DEVICES=$CHIP TT_BIO_LEASE_CARDS=$CHIP TT_BIO_LEASE_HOLDER=worker:bxf-of3
export TT_BIO_CACHE=/home/ttuser/bzg/cache BOLTZ_CACHE=/home/ttuser/bzg/cache
export TT_METAL_CACHE=$T/.metal-cache-c$CHIP PYTHONPATH=$T OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
F=""; [ $MODE = fast ] && F=--fast
IN=28VJ_512,9HL2_512
cd $T
for leg in a1: b1:--no-cache-clear b2:--no-cache-clear a2:; do
  tag=${leg%%:*}; flag=${leg##*:}
  echo "$(date -u +%FT%TZ) start $tag [$flag] load=$(cut -d' ' -f1-3 /proc/loadavg)" >> $L
  timeout 1800 $PY $T/perf/bxf_of3/served_timeline.py --tree $T --data $B/spd-data $F --samples 1 \
    $flag --inputs $IN --out $O/$MODE-$tag.json > $O/$MODE-$tag.out 2>&1
  rc=$?; echo "$(date -u +%FT%TZ) end $tag rc=$rc $(grep -h '^\[stl\] p2' $O/$MODE-$tag.out | tr '\n' ' ')" >> $L
done
echo "$(date -u +%FT%TZ) CACHEAB LANE DONE" >> $L
