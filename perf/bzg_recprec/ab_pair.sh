#!/bin/bash
# One paired lever A/B on one Galaxy chip for bzg-recycle-precision: ON/OFF alternating inside one process,
# so the host drift both arms share cancels. The chip's lock is held across the reset and the folds, because
# a .33 chip whose last process exited refuses the next open and a sibling reset under a running leg is the
# SIGBUS bzg-precision-graded chased (perf/bzg_precision/ab_pair.sh).
#
#   bash perf/bzg_recprec/ab_pair.sh <chip> <target> <pairs> <levers> <tag>
set -u
CHIP=$1; TARGET=$2; REP=$3; LEV=$4; TAG=$5
ROW=/home/ttuser/bzg/bzg-recycle-precision; T=$ROW/tt-bio

exec 9> /tmp/bzg-chip-$CHIP.lock
flock -w 7200 9 || { echo "$(date -u +%FT%TZ) $TAG: chip $CHIP busy for 2 h, giving up"; exit 4; }

cd $ROW
flock /tmp/bzg-recycle-precision-reset.lock env PATH=/home/ttuser/bzg/env/bin:$PATH \
  timeout 300 tt-smi -r $CHIP >> $ROW/ab_${TAG}_reset.log 2>&1
cd $T
env TT_VISIBLE_DEVICES=$CHIP TT_BIO_LEASE_CARDS=$CHIP TT_BIO_LEASE_HOLDER=worker:bzg-recycle-precision \
    TT_METAL_CACHE=$ROW/mcache/c$CHIP TT_BIO_CACHE=/home/ttuser/bzg/cache BOLTZ_CACHE=/home/ttuser/bzg/cache \
    TT_BIO_LEVERS=${TT_BIO_LEVERS:-} \
    OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 TORCH_NUM_THREADS=2 \
  timeout 7200 taskset -c $((CHIP)),$((CHIP + 32)) /home/ttuser/bzg/env/bin/python perf/of3_4xpd/xmodel_ab.py \
    --model boltz2 --size 512 --target $TARGET --tree $T --repeat $REP --label $TAG \
    --ab-lever $LEV --out $ROW/ab_$TAG.json >> $ROW/ab_$TAG.log 2>&1
rc=$?
echo "$(date -u +%FT%TZ) $TAG rc=$rc"
exit $rc
