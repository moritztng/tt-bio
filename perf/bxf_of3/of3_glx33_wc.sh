#!/usr/bin/env bash
# bxf-of3 on Galaxy .33: the WIDTH CURVE with the atom legs BATCHED over the member axis.
#
# The published curve (pass 23) was measured with the atom encoder/decoder looped per member,
# and it turned over at width 4. Batching those legs (275566b8e + 72544fcf6) took -0.056 s a
# member off fast and -0.031 s off normal, which is dispatch the loop was paying, so the
# optimum can move right. This re-reads widths 2/4/6/8 with the batched legs on one chip in
# one load environment, with a width-4 leg first and last as the drift control and the
# looped width 4 in the middle to tie back to the published curve.
#
# Usage: of3_glx33_wc.sh <chip> <fast|normal>
set -u
CHIP=$1; MODE=$2
WT=/home/ttuser/bxf/bxf-of3
PY=/home/ttuser/bzg/env/bin/python3
GUARD=/home/ttuser/bzg/census/guard.sh
O=$WT/artifacts/bxf-of3/glx33wc
mkdir -p $O
export TT_VISIBLE_DEVICES=$CHIP TT_BIO_LEASE_CARDS=$CHIP TT_BIO_LEASE_HOLDER=worker:bxf-of3
export TT_BIO_CACHE=/home/ttuser/bzg/cache BOLTZ_CACHE=/home/ttuser/bzg/cache
export TT_METAL_CACHE=$WT/.metal-cache-c$CHIP PYTHONPATH=$WT
export TT_BIO_LEASE_TIMEOUT=3600
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
cd $WT
FASTARG=""; [ "$MODE" = fast ] && FASTARG="--fast"
L=$O/c$CHIP-$MODE.log
echo "$(date -u +%FT%TZ) lane start chip=$CHIP mode=$MODE load=$(cut -d' ' -f1-3 /proc/loadavg)" >> $L
# tag:samples:extra
for leg in w4b_1:4: w2b:2: w6b:6: w8b:8: w4l:4:--atom-loop w4b_2:4:; do
  tag=${leg%%:*}; rest=${leg#*:}; S=${rest%%:*}; extra=${rest#*:}
  g=$(bash $GUARD 2>&1 | grep FOREIGN | grep -v "user=ttuser cwd=/home/ttuser/bxf/")
  [ -n "$g" ] && { echo "$(date -u +%FT%TZ) STOP foreign: $g" >> $L; exit 4; }
  stack=cl_pad,plm,zij; [ -n "$extra" ] && stack=zij
  echo "$(date -u +%FT%TZ) start $tag S=$S extra=$extra load=$(cut -d' ' -f1-3 /proc/loadavg)" >> $L
  timeout 2400 $PY perf/bxf_of3/unshared_cond.py --tree $WT $FASTARG \
      --samples $S --mps $S --member-cond --stack $stack $extra --reps 3 \
      --out $O/$MODE-$tag.json > $O/$MODE-$tag.log 2>&1
  rc=$?; echo "$(date -u +%FT%TZ) end $tag rc=$rc $(cat $O/$MODE-$tag.json 2>/dev/null | tr -d '\n' | head -c 400)" >> $L
done
touch $O/DONE-$MODE
echo "$(date -u +%FT%TZ) LANE DONE" >> $L
