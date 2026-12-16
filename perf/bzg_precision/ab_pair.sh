#!/bin/bash
# One paired lever A/B on one Galaxy chip: ON/OFF alternating inside one process, so the host drift they share
# cancels. Reset first, because a .33 chip whose last process exited refuses the next open.
#
#   bash perf/bzg_precision/ab_pair.sh <chip> <target> <repeat> <levers> <tag> [row-dir]
#
# The flock is the point. A chain that waited with `pgrep -f "$ROW/ab_bisect2.sh"` never matched a script
# launched as `./ab_bisect2.sh` (the cmdline holds the relative path), so the next chain started at once and
# `tt-smi -r` the chip under a running leg: both of this row's SIGBUS crashes in
# FDMeshCommandQueue::read_completion_queue were that, not a bad chip. Hold the chip's lock across reset AND
# folds and the question cannot come up again, whatever a caller gets wrong.
set -u
CHIP=$1; TARGET=$2; REP=$3; LEV=$4; TAG=$5
ROW=${6:-/home/ttuser/bzg/bzg-precision-graded}; T=$ROW/tt-bio

exec 9> /tmp/bzg-chip-$CHIP.lock
flock -w 7200 9 || { echo "$(date -u +%FT%TZ) $TAG: chip $CHIP busy for 2 h, giving up"; exit 4; }

cd $ROW
flock /tmp/bzg-precision-graded-reset.lock env PATH=/home/ttuser/bzg/env/bin:$PATH \
  timeout 300 tt-smi -r $CHIP >> $ROW/ab_${TAG}_reset.log 2>&1
cd $T
env TT_VISIBLE_DEVICES=$CHIP TT_BIO_LEASE_CARDS=$CHIP TT_BIO_LEASE_HOLDER=worker:bzg-precision-graded \
    TT_METAL_CACHE=$ROW/run1/mcache/c$CHIP TT_BIO_CACHE=/home/ttuser/bzg/cache BOLTZ_CACHE=/home/ttuser/bzg/cache \
    OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 TORCH_NUM_THREADS=2 \
  timeout 7200 /home/ttuser/bzg/env/bin/python perf/of3_4xpd/xmodel_ab.py \
    --model boltz2 --size 512 --target $TARGET --tree $T --repeat $REP --label $TAG \
    --ab-lever $LEV --out $ROW/ab_$TAG.json >> $ROW/ab_$TAG.log 2>&1
rc=$?
echo "$(date -u +%FT%TZ) $TAG rc=$rc"
exit $rc
