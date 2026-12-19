#!/usr/bin/env bash
# bxf-of3 on Galaxy .33: run one perf/bxf_of3 bench script pinned to a chip, under the pod guard.
# Usage: of3_glx33_bench.sh <chip> <fast|normal> <script.py> [tag] [extra args...]
set -u
CHIP=$1 MODE=$2 SCRIPT=$3 TAG=${4:-b}; shift 4 || shift 3
WT=/home/ttuser/bxf/bxf-of3; PY=/home/ttuser/bzg/env/bin/python3; GUARD=/home/ttuser/bzg/census/guard.sh
O=$WT/artifacts/bxf-of3/glx33bench; mkdir -p $O; L=$O/c$CHIP.log
export TT_VISIBLE_DEVICES=$CHIP TT_BIO_LEASE_CARDS=$CHIP TT_BIO_LEASE_HOLDER=worker:bxf-of3
export TT_BIO_CACHE=/home/ttuser/bzg/cache BOLTZ_CACHE=/home/ttuser/bzg/cache
export TT_METAL_CACHE=$WT/.metal-cache-c$CHIP PYTHONPATH=$WT OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
F=""; [ $MODE = fast ] && F=--fast
cd $WT
g=$(bash $GUARD 2>&1 | grep FOREIGN | grep -v "user=ttuser cwd=/home/ttuser/bxf/")
[ -n "$g" ] && { echo "$(date -u +%FT%TZ) STOP foreign: $g" >> $L; exit 4; }
echo "$(date -u +%FT%TZ) chip $CHIP $MODE $SCRIPT $TAG tree $(git rev-parse --short HEAD) start" >> $L
timeout 2400 $PY perf/bxf_of3/$SCRIPT $F --tree $WT --out $O/${MODE}-$TAG.json "$@" \
    > $O/${MODE}-$TAG.log 2>&1
rc=$?; echo "$(date -u +%FT%TZ) BENCH DONE rc=$rc $(tail -3 $O/${MODE}-$TAG.log | tr '\n' ' ' | cut -c1-300)" >> $L
