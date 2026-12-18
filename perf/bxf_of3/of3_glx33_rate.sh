#!/usr/bin/env bash
# bxf-of3 on Galaxy .33: the width-6 RATE READ end to end through the serving path, with real
# targets, gated on the bucket digest.
#
# This is a RELATIVE read, not the verdict cell: .33 carries other people's work and sits at
# loadavg 16-20, so the absolute seconds are not the page cell and are not quoted as one. What
# it does settle is whether a batch of REAL targets -- eleven distinct atom counts, which only
# the bucket lets share a trajectory -- actually goes faster per fold than folding them one at
# a time, inside one chip, in one session, with a width-1 arm first and last as the drift
# control. The absolute bar cell still needs a quiet box under benchlock.
#
# Usage: of3_glx33_rate.sh <chip> <fast|normal>
set -u
CHIP=$1; MODE=$2
WT=/home/ttuser/bxf/bxf-of3
PY=/home/ttuser/bzg/env/bin/python3
GUARD=/home/ttuser/bzg/census/guard.sh
DATA=/home/ttuser/bxf/spd-data
IN=28VJ_512,9DBP_512,9HL2_512,9LLG_512,9LV4_512,9PCQ_512,9TH6_512,9TY2_512,9W3L_512,9W89_512,9W8A_512
# The pricing gate is a JUDGED grade, not an automatic threshold: the bucket is not bit-exact
# (proved: no leak, the pad reaches nothing, the no-op case is exact), so what decides it is
# whether the bucketed structures are as good on the reference set. A turn that has read
# `bgrade33` with perf/spd/grade.py creates this sentinel; until then nothing is priced.
G=$WT/artifacts/bxf-of3/bgrade33/BUCKET-GRADED-OK
O=$WT/artifacts/bxf-of3/rate33; mkdir -p $O; L=$O/c$CHIP-$MODE.log
export TT_VISIBLE_DEVICES=$CHIP TT_BIO_LEASE_CARDS=$CHIP TT_BIO_LEASE_HOLDER=worker:bxf-of3
export TT_BIO_CACHE=/home/ttuser/bzg/cache BOLTZ_CACHE=/home/ttuser/bzg/cache
export TT_METAL_CACHE=$WT/.metal-cache-c$CHIP PYTHONPATH=$WT
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
cd $WT
echo "$(date -u +%FT%TZ) lane start chip=$CHIP mode=$MODE tree=$(git rev-parse --short HEAD)" >> $L
# Nothing is priced before the bucket has been graded and the grade judged acceptable.
for _ in $(seq 1 960); do [ -f $G ] && break; sleep 30; done
[ -f $G ] || {
  echo "$(date -u +%FT%TZ) no graded-OK sentinel at $G after 8 h, not pricing" >> $L
  exit 5; }
echo "$(date -u +%FT%TZ) gate open: $(head -c 200 $G)" >> $L
FASTARG=""; [ "$MODE" = fast ] && FASTARG="--fast"
for leg in w1a:1 w4:4 w6:6 w1b:1; do
  tag=${leg%%:*}; W=${leg##*:}
  g=$(bash $GUARD 2>&1 | grep FOREIGN | grep -v "user=ttuser cwd=/home/ttuser/bxf/")
  [ -n "$g" ] && { echo "$(date -u +%FT%TZ) STOP foreign: $g" >> $L; exit 4; }
  echo "$(date -u +%FT%TZ) start $tag width=$W load=$(cut -d' ' -f1-3 /proc/loadavg)" >> $L
  timeout 7200 $PY perf/bxf_of3/rate.py --tree $WT --data $DATA --inputs $IN $FASTARG \
      --samples 1 --width $W --passes 2 --out $O/$MODE-$tag.json > $O/$MODE-$tag.log 2>&1
  rc=$?
  echo "$(date -u +%FT%TZ) end $tag rc=$rc $(grep -h RATE $O/$MODE-$tag.log | tail -1)" >> $L
done
touch $O/DONE-$MODE
echo "$(date -u +%FT%TZ) LANE DONE" >> $L
