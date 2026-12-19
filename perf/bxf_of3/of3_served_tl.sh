#!/usr/bin/env bash
# bxf-of3 on Galaxy .33: stage-by-stage attribution of the SERVED fold (the 12.5 s rate-cell fold).
# Usage: of3_served_tl.sh <chip> <fast|normal>
set -u
CHIP=$1 MODE=$2
B=/home/ttuser/bxf; T=$B/bxf-of3; PY=/home/ttuser/bzg/env/bin/python3
O=$T/artifacts/bxf-of3/stl; mkdir -p $O; L=$O/c$CHIP-$MODE.log
export TT_VISIBLE_DEVICES=$CHIP TT_BIO_LEASE_CARDS=$CHIP TT_BIO_LEASE_HOLDER=worker:bxf-of3
export TT_BIO_CACHE=/home/ttuser/bzg/cache BOLTZ_CACHE=/home/ttuser/bzg/cache
export TT_METAL_CACHE=$T/.metal-cache-c$CHIP PYTHONPATH=$T OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
IN=28VJ_512,9DBP_512,9HL2_512
F=""; [ $MODE = fast ] && F=--fast
echo "$(date -u +%FT%TZ) chip $CHIP $MODE tree $(git -C $T rev-parse --short HEAD) start load=$(cut -d' ' -f1-3 /proc/loadavg)" >> $L
cd $T
timeout 3000 $PY $T/perf/bxf_of3/served_timeline.py --tree $T --data $B/spd-data $F \
  --samples 1 --inputs $IN --out $O/$MODE.json > $O/$MODE.out 2>&1
rc=$?; echo "$(date -u +%FT%TZ) end rc=$rc $(grep -c '^\[stl\]' $O/$MODE.out) folds" >> $L
echo "$(date -u +%FT%TZ) STL LANE DONE" >> $L
