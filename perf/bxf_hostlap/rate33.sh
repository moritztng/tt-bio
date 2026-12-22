#!/usr/bin/env bash
# bxf-hostlap: ABBA rate cell of the shared host prefetch, one model on one chip.
# Usage: rate33.sh <chip> <model> [extra rate.py args...]. Threads: set by the caller (THREADS).
set -u
CHIP=$1 MODEL=$2; shift 2
B=${BXF_ROOT:-$PWD}; T=${WORK_DIR:-$B}; PY=${PY:-python3}
O=$T/artifacts/bxf-hostlap/rate; mkdir -p "$O"; L=$O/lane-c$CHIP.log
export TT_VISIBLE_DEVICES=$CHIP TT_BIO_LEASE_CARDS=$CHIP TT_BIO_LEASE_HOLDER=worker:bxf-hostlap
export TT_BIO_CACHE=${TT_BIO_CACHE:-$HOME/.cache/tt-bio} BOLTZ_CACHE=${BOLTZ_CACHE:-${TT_BIO_CACHE:-$HOME/.cache/tt-bio}}
if [ -n "${TT_BIO_OPENDDE_V2:-}" ]; then export TT_BIO_OPENDDE_V2; fi
export TT_METAL_CACHE=$T/.metal-cache-c$CHIP PYTHONPATH=$T
TH=${THREADS:-8}; export OMP_NUM_THREADS=$TH MKL_NUM_THREADS=$TH OPENBLAS_NUM_THREADS=$TH NUMEXPR_NUM_THREADS=$TH
export TT_BIO_PREFETCH_THREADS=${PF_THREADS:-4}
IN=${IN:-9TH6_512,9W89_512,9LLG_512,9LV4_512,9PCQ_512,9TY2_512,9W3L_512}
cd "$T" || exit 1
echo "$(date -u +%FT%TZ) chip $CHIP $MODEL tree $(git rev-parse --short HEAD) start pid $$ load=$(cut -d' ' -f1 /proc/loadavg)" >> "$L"
timeout 7200 "$PY" perf/bxf_hostlap/rate.py --model "$MODEL" --data "${DATA_DIR:-$B/spd-data}" --inputs "$IN" \
  --out "$O/$MODEL.json" "$@" > "$O/$MODEL.out" 2>&1
echo "$(date -u +%FT%TZ) RATE DONE rc=$? $(grep '^\[rate\] ABBA' "$O/$MODEL.out")" >> "$L"
