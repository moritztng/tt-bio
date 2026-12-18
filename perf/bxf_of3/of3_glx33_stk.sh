#!/usr/bin/env bash
# bxf-of3 on Galaxy .33: page-cell ABBA (base-stack-stack-base, warm median of 4, in-fold AICLK, 160 W) of a
# candidate lever STACK, the screen's movers taken together. Stacked perturbations are strongly sub-additive,
# so the stack is timed and graded as one thing, never summed from the singles.
# Usage: of3_glx33_stk.sh <chip> <fast|normal> <+lever,+lever,...> [tag]
set -u
CHIP=$1 MODE=$2 LV=$3 TAG=${4:-stk}
WT=/home/ttuser/bxf/bxf-of3; PY=/home/ttuser/bzg/env/bin/python3; GUARD=/home/ttuser/bzg/census/guard.sh
O=$WT/artifacts/bxf-of3/glx33stk; mkdir -p $O; L=$O/c$CHIP.log
export TT_VISIBLE_DEVICES=$CHIP TT_BIO_LEASE_CARDS=$CHIP TT_BIO_LEASE_HOLDER=worker:bxf-of3
export TT_BIO_CACHE=/home/ttuser/bzg/cache BOLTZ_CACHE=/home/ttuser/bzg/cache
export TT_METAL_CACHE=$WT/.metal-cache-c$CHIP PYTHONPATH=$WT OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
F=""; [ $MODE = fast ] && F=--fast
cd $WT
echo "$(date -u +%FT%TZ) chip $CHIP $MODE $TAG levers '$LV' tree $(git rev-parse --short HEAD)" >> $L
for leg in base1 stk1 stk2 base2; do
  g=$(bash $GUARD 2>&1 | grep FOREIGN | grep -v "user=ttuser cwd=/home/ttuser/bxf/")
  [ -n "$g" ] && { echo "$(date -u +%FT%TZ) STOP foreign: $g" >> $L; exit 4; }
  case $leg in stk*) A="$LV";; *) A="";; esac
  tag=${MODE:0:1}_${TAG}_${leg}_c$CHIP
  TT_BIO_LEVERS="$A" timeout 1800 $PY perf/bxf_of3/hostprof.py --tree $WT --repeat 4 $F --label $tag \
      --out $O/$tag.json > $O/$tag.log 2>&1
  rc=$?
  pl=$($PY -c "import json;d=json.load(open('$O/$tag.json'));print(d['folds'][-1]['plddt'] if d.get('folds') else '')" 2>/dev/null)
  echo "$(date -u +%FT%TZ) $tag rc=$rc $(grep -h MEDIAN $O/$tag.log | cut -c1-140) plddt=$pl" >> $L
done
echo "$(date -u +%FT%TZ) STK LANE DONE" >> $L
