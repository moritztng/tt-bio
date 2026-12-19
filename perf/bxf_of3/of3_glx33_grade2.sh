#!/usr/bin/env bash
# bxf-of3 on Galaxy .33: grade a CANDIDATE LEVER STACK against the shipped OpenFold3 Blackhole sets.
# base arm = the shipped set for this mode, test arm = the same set plus the stack. 11 complexes, seed 101 + 3
# warm (4 seeds), untimed, guarded between arms. Score on pc with perf/spd/grade.py.
# Usage: of3_glx33_grade2.sh <chip> <s11|s512> <fast|normal> <+lever,+lever,...> <tag>
set -u
CHIP=$1 SET=$2 MODE=$3 LV=$4 TAG=$5
WT=/home/ttuser/bxf/bxf-of3; PY=/home/ttuser/bzg/env/bin/python3; GUARD=/home/ttuser/bzg/census/guard.sh
O=$WT/artifacts/bxf-of3/glx33grade2; mkdir -p $O; L=$O/c$CHIP.log
export TT_VISIBLE_DEVICES=$CHIP TT_BIO_LEASE_CARDS=$CHIP TT_BIO_LEASE_HOLDER=worker:bxf-of3
export TT_BIO_CACHE=/home/ttuser/bzg/cache BOLTZ_CACHE=/home/ttuser/bzg/cache
export TT_METAL_CACHE=$WT/.metal-cache-c$CHIP PYTHONPATH=$WT OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
S11=9TH6,9W89,9W8A,9TY2,9W3L,9LV4,9LLG,28VJ,9HL2,9DBP,9PCQ
[ $SET = s512 ] && IN=$(echo $S11 | sed "s/,/_512,/g; s/$/_512/") || IN=$S11
if [ $MODE = fast ]; then P=f; M=":fast"; else P=n; M=""; fi
cd $WT
echo "$(date -u +%FT%TZ) chip $CHIP $SET $MODE tag $TAG levers '$LV' tree $(git rev-parse --short HEAD)" >> $L
for arm in base test; do
  g=$(bash $GUARD 2>&1 | grep FOREIGN | grep -v "user=ttuser cwd=/home/ttuser/bxf/")
  [ -n "$g" ] && { echo "$(date -u +%FT%TZ) STOP foreign: $g" >> $L; exit 4; }
  [ $arm = base ] && spec="${P}base$M" || spec="${P}test$M:L=$LV"
  d=$O/$TAG-$SET-$P$arm
  echo "$(date -u +%FT%TZ) start $d arm=$spec" >> $L
  timeout 5400 $PY perf/spd/bench.py --model openfold3 --out $d/c$CHIP --chip $CHIP --arm "$spec" \
      --inputs "$IN" --seed 101 --warm 3 --data /home/ttuser/bxf/spd-data > $d.log 2>&1
  rc=$?; echo "$(date -u +%FT%TZ) end $d rc=$rc" >> $L
done
echo "$(date -u +%FT%TZ) GRADE2 LANE DONE" >> $L
