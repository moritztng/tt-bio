#!/usr/bin/env bash
# bxf-of3 on Galaxy .33: which lever group of the new fast set hits the static-CB / L1 clash after sample 0.
# Usage: of3_glx33_bis.sh <chip> <tag> <lever-edit> [<tag> <lever-edit> ...]   (one cold + one warm fold each)
set -u
CHIP=$1; shift
WT=/home/ttuser/bxf/bxf-of3
PY=/home/ttuser/bzg/env/bin/python3
GUARD=/home/ttuser/bzg/census/guard.sh
O=$WT/artifacts/bxf-of3/glx33bis
mkdir -p $O
export TT_VISIBLE_DEVICES=$CHIP TT_BIO_LEASE_CARDS=$CHIP TT_BIO_LEASE_HOLDER=worker:bxf-of3
export TT_BIO_CACHE=/home/ttuser/bzg/cache BOLTZ_CACHE=/home/ttuser/bzg/cache
export TT_METAL_CACHE=$WT/.metal-cache-c$CHIP PYTHONPATH=$WT
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
cd $WT
L=$O/c$CHIP.log
while [ $# -ge 2 ]; do
  tag=$1 lv=$2; shift 2
  g=$(bash $GUARD 2>&1 | grep FOREIGN | grep -v "user=ttuser cwd=/home/ttuser/bxf/")
  [ -n "$g" ] && { echo "$(date -u +%FT%TZ) STOP foreign: $g" >> $L; exit 4; }
  echo "$(date -u +%FT%TZ) start $tag L=$lv" >> $L
  TT_BIO_LEVERS="$lv" timeout 900 $PY perf/bxf_of3/hostprof.py --tree $WT --repeat 1 --fast --label $tag \
      --out $O/$tag.json > $O/$tag.log 2>&1
  rc=$?
  echo "$(date -u +%FT%TZ) end $tag rc=$rc clash=$(grep -c 'clash with L1' $O/$tag.log)" >> $L
done
echo "$(date -u +%FT%TZ) LANE DONE" >> $L
