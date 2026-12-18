#!/usr/bin/env bash
# bxf-ddev2: accuracy folds for lever trimul_t1_xn8 on OpenDDE v2 (c_z = 512), NORMAL mode, on BH Galaxy .33.
# One arm per chip, 11 complexes x 4 seeds (101 + 3 warm). Folds only: .33 has neither DockQ nor the *_512
# reference CIFs, so perf/spd/grade.py runs on qb1 over the copied run dirs.
# Usage: xn8_grade_fold.sh <chip> <s11-base|s11-xn8|s512-base|s512-xn8>
set -u
CHIP=$1 ARM=$2
WT=/home/ttuser/bxf/bxf-ddev2-xn8
PY=/home/ttuser/bzg/env/bin/python3
G=$WT/artifacts/bxf-ddev2/xn8grade
mkdir -p $G
export TT_VISIBLE_DEVICES=$CHIP TT_BIO_LEASE_CARDS=$CHIP TT_BIO_LEASE_HOLDER=worker:bxf-ddev2
export TT_BIO_CACHE=/home/ttuser/bzg/cache BOLTZ_CACHE=/home/ttuser/bzg/cache
export TT_METAL_CACHE=$WT/.metal-cache-c$CHIP PYTHONPATH=$WT
export TT_BIO_OPENDDE_V2=/home/ttuser/bxf/drop/opendde_v2_rc_bf16.pt
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
mkdir -p $TT_METAL_CACHE
S11=9TH6,9W89,9W8A,9TY2,9W3L,9LV4,9LLG,28VJ,9HL2,9DBP,9PCQ
S512=$(echo $S11 | sed 's/,/_512,/g; s/$/_512/')
case $ARM in
  s11-base)  SPEC="xn8base";                  IN=$S11;;
  s11-xn8)   SPEC="xn8:L=+trimul_t1_xn8";     IN=$S11;;
  s512-base) SPEC="xn8base";                  IN=$S512;;
  s512-xn8)  SPEC="xn8:L=+trimul_t1_xn8";     IN=$S512;;
  *) echo "bad arm"; exit 2;;
esac
cd $WT || exit 1
L=$G/$ARM.log
echo "$(date -u +%FT%TZ) chip $CHIP arm $ARM spec $SPEC tree $(git rev-parse --short HEAD)" >> $L
timeout 21600 $PY perf/spd/bench.py --model opendde-v2 --out $G/$ARM/c$CHIP --chip $CHIP --arm "$SPEC" \
    --inputs "$IN" --seed 101 --warm 3 --samples 1 --data /home/ttuser/bxf/spd-data >> $L 2>&1
rc=$?
echo "$(date -u +%FT%TZ) rc=$rc arm=$ARM chip=$CHIP" >> $L
