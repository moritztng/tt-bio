#!/usr/bin/env bash
# bxf-of3 on .33: the trunk's own stages (msa_embed, template, msa_module, pairformer trace, glue)
# at real served depth, with each target's built MSA row count beside them.
# Usage: of3_trunkdetail.sh <chip> <fast|normal> <real|shallow> <inputs-csv>
set -u
CHIP=$1 MODE=$2 DEPTH=$3 IN=$4
B=/home/ttuser/bxf; T=$B/bxf-of3; PY=/home/ttuser/bzg/env/bin/python3
O=$T/artifacts/bxf-of3/trunkdetail; mkdir -p $O; L=$O/c$CHIP-$MODE-$DEPTH.log
D=$B/spd-data; [ $DEPTH = shallow ] && D=$T/artifacts/bxf-of3/shallow/data
export TT_VISIBLE_DEVICES=$CHIP TT_BIO_LEASE_CARDS=$CHIP TT_BIO_LEASE_HOLDER=worker:bxf-of3
export TT_BIO_CACHE=/home/ttuser/bzg/cache BOLTZ_CACHE=/home/ttuser/bzg/cache
export TT_METAL_CACHE=$T/.metal-cache-c$CHIP PYTHONPATH=$T OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
F=""; [ $MODE = fast ] && F=--fast
echo "$(date -u +%FT%TZ) chip $CHIP $MODE $DEPTH start load=$(cut -d' ' -f1-3 /proc/loadavg)" >> $L
cd $T
timeout 3000 $PY $T/perf/bxf_of3/served_timeline.py --tree $T --data $D $F --samples 1 \
  --inputs $IN --out $O/$MODE-$DEPTH-c$CHIP.json > $O/$MODE-$DEPTH-c$CHIP.out 2>&1
rc=$?; echo "$(date -u +%FT%TZ) end rc=$rc" >> $L
echo "$(date -u +%FT%TZ) TRUNKDETAIL LANE DONE" >> $L
