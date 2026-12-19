#!/usr/bin/env bash
# bxf-hostlap on Galaxy .33: ABBA rate cell of the shared host prefetch, one model on one chip.
# Usage: rate33.sh <chip> <model> [extra rate.py args...]. Threads: LAW 1219E cap, set by the caller (THREADS).
set -u
CHIP=$1 MODEL=$2; shift 2
B=/home/ttuser/bxf; T=$B/bxf-hostlap; PY=/home/ttuser/bzg/env/bin/python3
O=$T/artifacts/bxf-hostlap/rate; mkdir -p $O; L=$O/lane-c$CHIP.log
export TT_VISIBLE_DEVICES=$CHIP TT_BIO_LEASE_CARDS=$CHIP TT_BIO_LEASE_HOLDER=worker:bxf-hostlap
export TT_BIO_CACHE=/home/ttuser/bzg/cache BOLTZ_CACHE=/home/ttuser/bzg/cache
export TT_BIO_OPENDDE_V2=${TT_BIO_OPENDDE_V2:-/home/ttuser/bxf/drop/opendde_v2_rc_bf16.pt}  # weights not public, staged by bxf-ddev2
export TT_METAL_CACHE=$T/.metal-cache-c$CHIP PYTHONPATH=$T
TH=${THREADS:-8}; export OMP_NUM_THREADS=$TH MKL_NUM_THREADS=$TH OPENBLAS_NUM_THREADS=$TH NUMEXPR_NUM_THREADS=$TH
export TT_BIO_PREFETCH_THREADS=${PF_THREADS:-4}
IN=${IN:-9TH6_512,9W89_512,9LLG_512,9LV4_512,9PCQ_512,9TY2_512,9W3L_512}
cd $T
echo "$(date -u +%FT%TZ) chip $CHIP $MODEL tree $(git rev-parse --short HEAD) start pid $$ load=$(cut -d' ' -f1 /proc/loadavg)" >> $L
timeout 7200 $PY perf/bxf_hostlap/rate.py --model $MODEL --data $B/spd-data --inputs $IN \
  --out $O/$MODEL.json "$@" > $O/$MODEL.out 2>&1
echo "$(date -u +%FT%TZ) RATE DONE rc=$? $(grep '^\[rate\] ABBA' $O/$MODEL.out)" >> $L
