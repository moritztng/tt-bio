#!/usr/bin/env bash
# bxf-of3 on Galaxy .33: GRADE the atom-block bucket on the accuracy set.
#
# The bucket is not bit-exact and never could be: it moves every tile boundary on the atom
# axis, and the poison test (bucket33/stage-poison-fast.json) proved the pad itself cannot
# change an answer, so what is left is arithmetic shape. Aligned RMSD between the arms is
# 1.16 A (9LLG) to 9.95 A (28VJ normal), which is above the seed floor, so the question is not
# "did the structure move" -- it did -- but "is the bucketed structure as GOOD". That is a
# grade against the reference set, the same way every other non-bit-exact lever is judged.
#
# base arm = bucket off, test arm = bucket 8. Nothing else differs: one tree, one card, one
# session, the env var is the only change.
#
# Usage: of3_glx33_bgrade.sh <chip> <s11|s512> <fast|normal>
set -u
CHIP=$1; SET=$2; MODE=$3
WT=/home/ttuser/bxf/bxf-of3
PY=/home/ttuser/bzg/env/bin/python3
GUARD=/home/ttuser/bzg/census/guard.sh
O=$WT/artifacts/bxf-of3/bgrade33; mkdir -p $O; L=$O/c$CHIP-$SET-$MODE.log
export TT_VISIBLE_DEVICES=$CHIP TT_BIO_LEASE_CARDS=$CHIP TT_BIO_LEASE_HOLDER=worker:bxf-of3
export TT_BIO_CACHE=/home/ttuser/bzg/cache BOLTZ_CACHE=/home/ttuser/bzg/cache
export TT_METAL_CACHE=$WT/.metal-cache-c$CHIP PYTHONPATH=$WT
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
S11=9TH6,9W89,9W8A,9TY2,9W3L,9LV4,9LLG,28VJ,9HL2,9DBP,9PCQ
[ $SET = s512 ] && IN=$(echo $S11 | sed "s/,/_512,/g; s/$/_512/") || IN=$S11
if [ $MODE = fast ]; then P=f; M=":fast"; else P=n; M=""; fi
cd $WT
echo "$(date -u +%FT%TZ) start chip=$CHIP set=$SET mode=$MODE tree=$(git rev-parse --short HEAD)" >> $L
for arm in base test; do
  g=$(bash $GUARD 2>&1 | grep FOREIGN | grep -v "user=ttuser cwd=/home/ttuser/bxf/")
  [ -n "$g" ] && { echo "$(date -u +%FT%TZ) STOP foreign: $g" >> $L; exit 4; }
  [ $arm = base ] && export OF3_ATOM_BUCKET=0 || export OF3_ATOM_BUCKET=8
  d=$O/$SET-$P$arm
  echo "$(date -u +%FT%TZ) start $arm OF3_ATOM_BUCKET=$OF3_ATOM_BUCKET -> $d" >> $L
  timeout 10800 $PY perf/spd/bench.py --model openfold3 --out $d/c$CHIP --chip $CHIP \
      --arm "${P}${arm}${M}" --inputs "$IN" --seed 101 --warm 3 \
      --data /home/ttuser/bxf/spd-data > $d.log 2>&1
  rc=$?; echo "$(date -u +%FT%TZ) end $arm rc=$rc" >> $L
done
touch $O/DONE-$SET-$MODE
echo "$(date -u +%FT%TZ) LANE DONE (score on pc with perf/spd/grade.py)" >> $L
