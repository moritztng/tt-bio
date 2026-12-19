#!/usr/bin/env bash
# bxf-hostlap on Galaxy .33: host-lane census of one model's served fold on one chip.
# Usage: census33.sh <chip> <model> [extra host_census args...]
set -u
CHIP=$1 MODEL=$2; shift 2
B=/home/ttuser/bxf; T=$B/bxf-hostlap; PY=/home/ttuser/bzg/env/bin/python3
O=$T/artifacts/bxf-hostlap/census; mkdir -p $O; L=$O/lane-c$CHIP.log
export TT_VISIBLE_DEVICES=$CHIP TT_BIO_LEASE_CARDS=$CHIP TT_BIO_LEASE_HOLDER=worker:bxf-hostlap
export TT_BIO_CACHE=/home/ttuser/bzg/cache BOLTZ_CACHE=/home/ttuser/bzg/cache
export TT_BIO_OPENDDE_V2=${TT_BIO_OPENDDE_V2:-/home/ttuser/bxf/drop/opendde_v2_rc_bf16.pt}  # weights not public, staged by bxf-ddev2
export TT_METAL_CACHE=$T/.metal-cache-c$CHIP PYTHONPATH=$T
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 NUMEXPR_NUM_THREADS=8
TAG=${TAG:-a}
IN=${IN:-28VJ_512,9DBP_512,9HL2_512}
cd $T
echo "$(date -u +%FT%TZ) chip $CHIP $MODEL tree $(git rev-parse --short HEAD) start load=$(cut -d' ' -f1 /proc/loadavg)" >> $L
if [ $MODEL = rfd4 ]; then
  timeout 3600 $PY perf/bxf_hostlap/rfd4_census.py --out $O/rfd4-$TAG.json "$@" > $O/rfd4-$TAG.out 2>&1
  echo "$(date -u +%FT%TZ) CENSUS DONE rc=$? $(grep -c "^\[census\]" $O/rfd4-$TAG.out) calls" >> $L; exit 0
fi
timeout 3600 $PY perf/bxf_hostlap/host_census.py --model $MODEL --data $B/spd-data --inputs $IN \
  --out $O/$MODEL.json "$@" > $O/$MODEL.out 2>&1
echo "$(date -u +%FT%TZ) CENSUS DONE rc=$? $(grep -c '^\[census\]' $O/$MODEL.out) folds" >> $L
