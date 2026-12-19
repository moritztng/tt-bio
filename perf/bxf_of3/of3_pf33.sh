#!/usr/bin/env bash
# bxf-of3 on Galaxy .33: one-process ABBA of the OpenFold3 one-slot host prefetch, now that the
# prefetch featurizer builds its conformers on ONE core (query.background_build). The earlier
# 24-thread form lost 0.7-1.6 s on every job that LAUNCHED a prefetch on this host.
# rate.py --abba runs warm / serial / prefetch / prefetch / serial in one process and digests every
# job's atoms, so the same cell reads the time and proves the arithmetic did not move.
# Usage: of3_pf33.sh <chip> <fast|normal> <tree>
set -u
CHIP=$1 MODE=$2 T=$3
B=/home/ttuser/bxf; PY=/home/ttuser/bzg/env/bin/python3
O=$B/artifacts/pf1219; mkdir -p $O; L=$O/c$CHIP-$MODE.log
export TT_VISIBLE_DEVICES=$CHIP TT_BIO_LEASE_CARDS=$CHIP TT_BIO_LEASE_HOLDER=worker:bxf-of3
export TT_BIO_CACHE=/home/ttuser/bzg/cache BOLTZ_CACHE=/home/ttuser/bzg/cache
export TT_METAL_CACHE=$B/bxf-of3/.metal-cache-c$CHIP PYTHONPATH=$T
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
F=""; [ "$MODE" = fast ] && F=--fast
{
  echo "$(date -u +%FT%TZ) chip $CHIP $MODE tree $T load $(cut -d' ' -f1-3 /proc/loadavg)"
  cd $T
  timeout 3000 $PY $T/perf/bxf_of3/rate.py --tree $T --data $B/spd-data --abba $F --samples 1 \
    --inputs 9TH6_512,9W89_512,9W8A_512,9TY2_512,9W3L_512,9LV4_512 \
    --out $O/c$CHIP-$MODE.json
  echo "$(date -u +%FT%TZ) end rc=$? load $(cut -d' ' -f1-3 /proc/loadavg)"
  echo "PF LANE DONE"
} >> $L 2>&1
