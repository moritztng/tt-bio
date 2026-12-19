#!/usr/bin/env bash
# bxf-of3 on Galaxy .33: confirmation grade of the exact shipped OpenFold3 Blackhole sets (new defaults) against
# main's sets (old defaults, rebuilt by lever edits), seed 101 + 3 warm (4 seeds), untimed. Waits for the chip's
# ABBA lane to finish first. Guarded between arms like the A/B driver.
# Usage: of3_glx33_grade.sh <chip> <s11|s512> <fast|normal>
set -u
CHIP=$1 SET=$2 MODE=$3
WT=/home/ttuser/bxf/bxf-of3
PY=/home/ttuser/bzg/env/bin/python3
GUARD=/home/ttuser/bzg/census/guard.sh
O=$WT/artifacts/bxf-of3/glx33grade
mkdir -p $O
export TT_VISIBLE_DEVICES=$CHIP TT_BIO_LEASE_CARDS=$CHIP TT_BIO_LEASE_HOLDER=worker:bxf-of3
export TT_BIO_CACHE=/home/ttuser/bzg/cache BOLTZ_CACHE=/home/ttuser/bzg/cache
export TT_METAL_CACHE=$WT/.metal-cache-c$CHIP PYTHONPATH=$WT
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
S11=9TH6,9W89,9W8A,9TY2,9W3L,9LV4,9LLG,28VJ,9HL2,9DBP,9PCQ
[ $SET = s512 ] && IN=$(echo $S11 | sed "s/,/_512,/g; s/$/_512/") || IN=$S11
TRUNK="-ref_memo,-triatt_sdpa_tail,-triatt_sdpa_f32s,-triatt_k1,-triatt_tail_t_pipe,-pair_x8t,-trimul_x8,-trimul_t1_psig,-trimul_t2_psig,-trimul_t1_hrr,-trimul_bres_bh,-opm_b8,+trimul_t2cm"
if [ $MODE = fast ]; then P=f; M=":fast"; OLD="$TRUNK,-ws_lut2,-dit_hifi2"; else P=n; M=""; OLD="$TRUNK,-pair_trans_pb,-ws_resid,-transition_b8,-pair_ln"; fi
L=$O/c$CHIP.log
until grep -q "LANE DONE\|STOP" $WT/artifacts/bxf-of3/glx33ab/c$CHIP.log 2>/dev/null; do sleep 30; done
cd $WT
echo "$(date -u +%FT%TZ) chip $CHIP $SET $MODE tree $(git rev-parse --short HEAD)" >> $L
for arm in base test; do
  g=$(bash $GUARD 2>&1 | grep FOREIGN | grep -v "user=ttuser cwd=/home/ttuser/bxf/")
  [ -n "$g" ] && { echo "$(date -u +%FT%TZ) STOP foreign: $g" >> $L; exit 4; }
  [ $arm = base ] && spec="${P}base$M:L=$OLD" || spec="${P}test$M"
  d=$O/$SET-$P$arm
  echo "$(date -u +%FT%TZ) start $d arm=$spec" >> $L
  timeout 3600 $PY perf/spd/bench.py --model openfold3 --out $d/c$CHIP --chip $CHIP --arm "$spec" \
      --inputs "$IN" --seed 101 --warm 3 --data /home/ttuser/bxf/spd-data > $d.log 2>&1
  rc=$?; echo "$(date -u +%FT%TZ) end $d rc=$rc" >> $L
done
echo "$(date -u +%FT%TZ) GRADE LANE DONE" >> $L
