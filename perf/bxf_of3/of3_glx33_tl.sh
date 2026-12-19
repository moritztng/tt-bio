#!/usr/bin/env bash
# bxf-of3 on Galaxy .33: re-bracket the page fold stage by stage ON THE SHIPPED SETS.
# Why now: the landed sets cut trunk DEVICE math by ~1.13 s a fold (floor re-read: 1.620 s fast /
# 1.826 s normal, was 2.754 / 3.175). The stage bracket in artifacts/bxf-of3/timeline/ predates them
# and was taken at loadavg 68, so it can no longer say which stage holds the card idle. Per-stage
# host_s vs synced_s plus outside_fold_s against the measured floor is what names the next lever.
# Usage: of3_glx33_tl.sh <chip> <fast|normal> [tag] [extra fold_timeline args...]
set -u
CHIP=$1 MODE=$2 TAG=${3:-tl}; shift 3 || shift $#
WT=/home/ttuser/bxf/bxf-of3; PY=/home/ttuser/bzg/env/bin/python3; GUARD=/home/ttuser/bzg/census/guard.sh
O=$WT/artifacts/bxf-of3/glx33tl; mkdir -p $O; L=$O/c$CHIP.log
export TT_VISIBLE_DEVICES=$CHIP TT_BIO_LEASE_CARDS=$CHIP TT_BIO_LEASE_HOLDER=worker:bxf-of3
export TT_BIO_CACHE=/home/ttuser/bzg/cache BOLTZ_CACHE=/home/ttuser/bzg/cache
export TT_METAL_CACHE=$WT/.metal-cache-c$CHIP PYTHONPATH=$WT OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
F=""; [ $MODE = fast ] && F=--fast
cd $WT
g=$(bash $GUARD 2>&1 | grep FOREIGN | grep -v "user=ttuser cwd=/home/ttuser/bxf/")
[ -n "$g" ] && { echo "$(date -u +%FT%TZ) STOP foreign: $g" >> $L; exit 4; }
echo "$(date -u +%FT%TZ) chip $CHIP $MODE $TAG tree $(git rev-parse --short HEAD) start" >> $L
timeout 1800 $PY perf/bxf_of3/fold_timeline.py $F --reps 3 --out $O/${MODE}-$TAG.json "$@" > $O/${MODE}-$TAG.log 2>&1
rc=$?; echo "$(date -u +%FT%TZ) TL DONE rc=$rc $(tail -c 600 $O/${MODE}-$TAG.log | tr -d "\n" | tail -c 400)" >> $L
