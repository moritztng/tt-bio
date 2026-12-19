#!/usr/bin/env bash
# bxf-of3 on .33: how much of the served trunk is MSA depth. DIAGNOSTIC, never a lever.
# Usage: of3_msadepth.sh <chip> <fast|normal> <max_msa>
set -u
CHIP=$1 MODE=$2 NM=$3
B=/home/ttuser/bxf; T=$B/bxf-of3; PY=/home/ttuser/bzg/env/bin/python3
O=$T/artifacts/bxf-of3/msadepth; mkdir -p $O; L=$O/c$CHIP-$MODE-$NM.log
export TT_VISIBLE_DEVICES=$CHIP TT_BIO_LEASE_CARDS=$CHIP TT_BIO_LEASE_HOLDER=worker:bxf-of3
export TT_BIO_CACHE=/home/ttuser/bzg/cache BOLTZ_CACHE=/home/ttuser/bzg/cache
export TT_METAL_CACHE=$T/.metal-cache-c$CHIP PYTHONPATH=$T OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
F=""; [ $MODE = fast ] && F=--fast
echo "$(date -u +%FT%TZ) chip $CHIP $MODE max_msa=$NM start load=$(cut -d' ' -f1-3 /proc/loadavg)" >> $L
cd $T
timeout 3000 $PY $T/perf/bxf_of3/served_timeline.py --tree $T --data $B/spd-data $F --samples 1 \
  --max-msa $NM --inputs 28VJ_512,9DBP_512,9HL2_512 --out $O/$MODE-$NM.json > $O/$MODE-$NM.out 2>&1
rc=$?; echo "$(date -u +%FT%TZ) end rc=$rc" >> $L
echo "$(date -u +%FT%TZ) MSADEPTH LANE DONE" >> $L
