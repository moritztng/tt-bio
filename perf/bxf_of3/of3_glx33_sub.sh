#!/usr/bin/env bash
# bxf-of3 on Galaxy .33: charge the fold's DEVICE time per kernel stage (pass 20).
# Why: the stage bracket puts 4.62 s of a 5.23 s fast fold on the card and two lever screens (~45 arms)
# are spent, so the next question is which kernel and how far it is from a ceiling, not which lever.
# Usage: of3_glx33_sub.sh <chip> <fast|normal> [tag]
set -u
CHIP=$1 MODE=$2 TAG=${3:-sub}
WT=/home/ttuser/bxf/bxf-of3; PY=/home/ttuser/bzg/env/bin/python3; GUARD=/home/ttuser/bzg/census/guard.sh
O=$WT/artifacts/bxf-of3/glx33sub; mkdir -p $O; L=$O/c$CHIP.log
export TT_VISIBLE_DEVICES=$CHIP TT_BIO_LEASE_CARDS=$CHIP TT_BIO_LEASE_HOLDER=worker:bxf-of3
export TT_BIO_CACHE=/home/ttuser/bzg/cache BOLTZ_CACHE=/home/ttuser/bzg/cache
export TT_METAL_CACHE=$WT/.metal-cache-c$CHIP PYTHONPATH=$WT OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
F=""; [ $MODE = fast ] && F=--fast
cd $WT
g=$(bash $GUARD 2>&1 | grep FOREIGN | grep -v "user=ttuser cwd=/home/ttuser/bxf/")
[ -n "$g" ] && { echo "$(date -u +%FT%TZ) STOP foreign: $g" >> $L; exit 4; }
echo "$(date -u +%FT%TZ) chip $CHIP $MODE $TAG tree $(git rev-parse --short HEAD) start" >> $L
timeout 3600 $PY perf/bxf_of3/subprof.py $F --tree $WT --families pf,dit \
    --out $O/${MODE}-$TAG.json > $O/${MODE}-$TAG.log 2>&1
rc=$?
echo "$(date -u +%FT%TZ) SUB DONE rc=$rc $(grep -h FAMILY $O/${MODE}-$TAG.log | head -6 | tr '\n' ' ')" >> $L
