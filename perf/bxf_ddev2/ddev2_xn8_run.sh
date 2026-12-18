#!/usr/bin/env bash
# bxf-ddev2 on BH Galaxy .33: price lever trimul_t1_xn8 inside OpenDDE v2's fold (c_z = 512, normal mode).
# One process per arm; ABBA by caller. Digest must MOVE for the lever to count as fired.
# Usage: ddev2_xn8_run.sh <chip> <base|xn8> <tag>
set -u
CHIP=$1 ARM=$2 TAG=$3
WT=/home/ttuser/bxf/bxf-ddev2-xn8
PY=/home/ttuser/bzg/env/bin/python3
O=$WT/artifacts/bxf-ddev2/xn8
mkdir -p $O
export TT_VISIBLE_DEVICES=$CHIP TT_BIO_LEASE_CARDS=$CHIP TT_BIO_LEASE_HOLDER=worker:bxf-ddev2
export TT_BIO_CACHE=/home/ttuser/bzg/cache BOLTZ_CACHE=/home/ttuser/bzg/cache
export TT_METAL_CACHE=$WT/.metal-cache-c$CHIP PYTHONPATH=$WT
export TT_BIO_OPENDDE_V2=/home/ttuser/bxf/drop/opendde_v2_rc_bf16.pt
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
mkdir -p $TT_METAL_CACHE
L=$O/${TAG}_c${CHIP}.log
case $ARM in
  base) SPEC="xn8base";;
  xn8)  SPEC="xn8:L=+trimul_t1_xn8";;
  *) echo "bad arm"; exit 2;;
esac
cd $WT || exit 1
echo "$(date -u +%FT%TZ) chip $CHIP arm $SPEC tree $(git rev-parse --short HEAD)" >> $L
timeout 2400 $PY perf/spd/bench.py --model opendde-v2 --out $O/$TAG-$ARM/c$CHIP --chip $CHIP --arm "$SPEC" \
    --inputs 9TH6_512 --seed 101 --warm 3 --samples 1 --data /home/ttuser/bxf/spd-data >> $L 2>&1
rc=$?
echo "$(date -u +%FT%TZ) rc=$rc arm=$ARM chip=$CHIP" >> $L
