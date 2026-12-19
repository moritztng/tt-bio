#!/usr/bin/env bash
# bxf-of3 on .33: the real MSA-depth ablation. `max_msa_seqs` never reaches OpenFold3's
# featurisation (3388/4759 rows either way), so depth is cut in the a3m itself: the same served
# targets folded on 35-row MSAs, the page fixture's depth. DIAGNOSTIC, never a lever.
# Usage: of3_shallow_msa.sh <chip> <fast|normal>
set -u
CHIP=$1 MODE=$2
B=/home/ttuser/bxf; T=$B/bxf-of3; PY=/home/ttuser/bzg/env/bin/python3
O=$T/artifacts/bxf-of3/shallow; mkdir -p $O; L=$O/c$CHIP-$MODE.log
export TT_VISIBLE_DEVICES=$CHIP TT_BIO_LEASE_CARDS=$CHIP TT_BIO_LEASE_HOLDER=worker:bxf-of3
export TT_BIO_CACHE=/home/ttuser/bzg/cache BOLTZ_CACHE=/home/ttuser/bzg/cache
export TT_METAL_CACHE=$T/.metal-cache-c$CHIP PYTHONPATH=$T OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
F=""; [ $MODE = fast ] && F=--fast
echo "$(date -u +%FT%TZ) chip $CHIP $MODE shallow start load=$(cut -d' ' -f1-3 /proc/loadavg)" >> $L
cd $T
timeout 3000 $PY $T/perf/bxf_of3/served_timeline.py --tree $T --data $O/data $F --samples 1 \
  --inputs 28VJ_512,9HL2_512 --out $O/$MODE.json > $O/$MODE.out 2>&1
rc=$?; echo "$(date -u +%FT%TZ) end rc=$rc" >> $L
echo "$(date -u +%FT%TZ) SHALLOW LANE DONE" >> $L
