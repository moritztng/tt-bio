#!/usr/bin/env bash
# bxf-of3 on .33: ONE target per process on the real alignments. The depth curve (one target,
# truncated copies) and the trunk-detail lane (several targets interleaved, real alignments)
# disagree 5x on msa_module at the SAME built depth. This isolates which of the two differences
# does it: same real data, one target per process.
# Usage: of3_solo_real.sh <chip> <fast|normal> <target>
set -u
CHIP=$1 MODE=$2 TGT=$3
B=/home/ttuser/bxf; T=$B/bxf-of3; PY=/home/ttuser/bzg/env/bin/python3
O=$T/artifacts/bxf-of3/solo; mkdir -p $O; L=$O/c$CHIP-$MODE.log
export TT_VISIBLE_DEVICES=$CHIP TT_BIO_LEASE_CARDS=$CHIP TT_BIO_LEASE_HOLDER=worker:bxf-of3
export TT_BIO_CACHE=/home/ttuser/bzg/cache BOLTZ_CACHE=/home/ttuser/bzg/cache
export TT_METAL_CACHE=$T/.metal-cache-c$CHIP PYTHONPATH=$T OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
F=""; [ $MODE = fast ] && F=--fast
echo "$(date -u +%FT%TZ) chip $CHIP $MODE solo $TGT start load=$(cut -d' ' -f1-3 /proc/loadavg)" >> $L
cd $T
timeout 1800 $PY $T/perf/bxf_of3/served_timeline.py --tree $T --data $B/spd-data $F --samples 1 \
  --inputs $TGT --out $O/$MODE-$TGT.json > $O/$MODE-$TGT.out 2>&1
rc=$?; echo "$(date -u +%FT%TZ) end $TGT rc=$rc" >> $L
