#!/bin/bash
# bxf-trimul: trimul_t1_wstream priced in OpenDDE v2's c_z=512 fold, bxf-ddev2's exact ABBA (normal mode, 9TH6_512,
# seed 101, warm 3, samples 1), on a .33 clone of bxf-ddev2's tree with the wstream commits cherry-picked
# (/home/ttuser/bzg/bxf-trimul/dd2ws). Usage: ddev2_ws.sh <chip> "<arms>"; one process per arm.
set -u
W=/home/ttuser/bzg/bxf-trimul; WT=$W/dd2ws; CHIP=$1; ARMS=${2:-base ws ws base}
exec >>"$W/dd2ws-c$CHIP.log" 2>&1
cd "$WT" || exit 1
export TT_VISIBLE_DEVICES=$CHIP TT_BIO_LEASE_CARDS=$CHIP TT_BIO_LEASE_HOLDER=worker:bxf-trimul
export TT_BIO_CACHE=/home/ttuser/bzg/cache BOLTZ_CACHE=/home/ttuser/bzg/cache TT_METAL_CACHE=$WT/.metal-cache-c$CHIP
export PYTHONPATH=$WT TT_BIO_OPENDDE_V2=/home/ttuser/bxf/drop/opendde_v2_rc_bf16.pt OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
for a in $ARMS; do S=base; [ "$a" = ws ] && S="ws:L=+trimul_t1_wstream"
  echo "=== $(date -u +%FT%TZ) chip $CHIP arm $a tree $(git rev-parse --short HEAD)"
  timeout 3600 /home/ttuser/bzg/env/bin/python3 perf/spd/bench.py --model opendde-v2 --out $W/dd2ws-out/$a-c$CHIP-$(date +%H%M%S) \
    --chip $CHIP --arm "$S" --inputs 9TH6_512 --seed 101 --warm 3 --samples 1 --data /home/ttuser/bxf/spd-data
  rc=$?; echo "rc=$rc"
done
echo "=== done $(date -u +%FT%TZ)"
