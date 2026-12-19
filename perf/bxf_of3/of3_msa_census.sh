#!/usr/bin/env bash
# bxf-of3 on Galaxy .33: MSA module census inside the SERVED fold (served_timeline.py --msa-census).
# Usage: of3_msa_census.sh <chip> <fast|normal> <tree> <outdir>
set -u
CHIP=$1 MODE=$2 TREE=$3 O=$4
B=/home/ttuser/bxf; PY=/home/ttuser/bzg/env/bin/python3; HERE=$(cd "$(dirname "$0")/../.." && pwd)
mkdir -p $O; L=$O/c$CHIP-$MODE.log
export TT_VISIBLE_DEVICES=$CHIP TT_BIO_LEASE_CARDS=$CHIP TT_BIO_LEASE_HOLDER=worker:bxf-of3
export TT_BIO_CACHE=/home/ttuser/bzg/cache BOLTZ_CACHE=/home/ttuser/bzg/cache
export TT_METAL_CACHE=$B/bxf-of3/.metal-cache-c$CHIP OMP_NUM_THREADS=16 MKL_NUM_THREADS=16
IN=${IN:-9TH6_512,9W89_512,9W8A_512,9TY2_512,9W3L_512,9LV4_512,28VJ_512}
F=""; [ $MODE = fast ] && F=--fast
echo "$(date -u +%FT%TZ) chip $CHIP $MODE tree $(git -C $TREE rev-parse --short HEAD) start load=$(cut -d' ' -f1-3 /proc/loadavg)" >> $L
cd $TREE
timeout 3000 $PY $HERE/perf/bxf_of3/served_timeline.py --tree $TREE --data $B/spd-data $F --msa-census \
  --samples 1 --inputs $IN --out $O/$MODE.json > $O/$MODE.out 2>&1
rc=$?; echo "$(date -u +%FT%TZ) end rc=$rc $(grep -c '^\[stl\]' $O/$MODE.out) folds" >> $L
echo "$(date -u +%FT%TZ) MSA CENSUS LANE DONE" >> $L
