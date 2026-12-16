#!/bin/bash
# Timing leg for ab_keep.py on one chip: pod guard before and every 5 min, chip lock, timing lock inside the probe.
#   ROW=/home/ttuser/bzg/bzg-cachekeep-grade CHIP=1 setsid nohup bash perf/bzg_cachekeep/ab.sh > $ROW/ab.log 2>&1 &
set -u
ROW=${ROW:-/home/ttuser/bzg/bzg-cachekeep-grade}; TREE=$ROW/tt-bio; K=${CHIP:-1}; NAME=${NAME:-ab_c$K}
export TT_BIO_CACHE=/home/ttuser/bzg/cache BOLTZ_CACHE=/home/ttuser/bzg/cache TT_METAL_CACHE=$ROW/mixed/mcache/c$K
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PATH=/home/ttuser/bzg/env/bin:$PATH
. $TREE/perf/bzg_precision/pod_lib.sh
CLAIM_N0=$(wc -l < $CLAIM)
why=$(foreign) && { echo "NOT LAUNCHING: $why"; exit 3; }
mkdir -p $ROW/out $TT_METAL_CACHE; cd $TREE
( exec 8>/tmp/bzg-chip-$K.lock; flock -w 600 8 || exit 6
  PYTHONPATH=$TREE TT_VISIBLE_DEVICES=$K TT_BIO_LEASE_CARDS=$K TT_BIO_LEASE_HOLDER=worker:bzg-cachekeep-grade \
    timeout 18000 taskset -c $K,$((K+32)) python perf/bzg_cachekeep/ab_keep.py --tree . --pairs ${PAIRS:-5} \
    --timing-lock /tmp/bzg-timing.lock --out $ROW/out/$NAME.json > $ROW/out/$NAME.log 2>&1; echo "rc=$?" ) &
P=$!
while kill -0 $P 2>/dev/null; do
  sleep 60
  why=$(foreign) && { echo "$(date -u +%FT%TZ) FOREIGN: $why"; pkill -INT -f "ab_keep.py .*$NAME"; sleep 30
    pkill -KILL -f "ab_keep.py .*$NAME"; exit 4; }
done
wait $P; echo "end $(date -u +%FT%TZ)"
