#!/usr/bin/env bash
# bxf-ddev2: one generic bench leg on Galaxy .33. Any arm spec, any width, any inputs.
# Usage: leg33.sh CHIP TAG SPEC INPUTS SAMPLES MPS WARM [extra bench.py flags...]
#   MPS "def" leaves the shipped cap alone; a number passes --max-parallel-samples.
set -u
CHIP=$1 TAG=$2 SPEC=$3 INPUTS=$4 SAMPLES=$5 MPS=$6 WARM=$7; shift 7
WT=${WT_OVERRIDE:-/home/ttuser/bxf/ddev2-ditact}   # WT_OVERRIDE runs the leg from a DIFFERENT tree (merge-tree verification)
PY=/home/ttuser/bzg/env/bin/python3
OUT=${OUTROOT:-$WT/artifacts/bxf-ddev2/leg33}
# TAG may carry a path (grade_dit17/s11-dit17/c13): the run dir is $OUT/$TAG, the log flattens it
mkdir -p "$OUT"
export TT_VISIBLE_DEVICES=$CHIP TT_BIO_LEASE_CARDS=$CHIP TT_BIO_LEASE_HOLDER=worker:bxf-ddev2
export TT_BIO_CACHE=/home/ttuser/bzg/cache BOLTZ_CACHE=/home/ttuser/bzg/cache
export TT_METAL_CACHE=/home/ttuser/bxf/bxf-ddev2-xn8/.metal-cache-c$CHIP PYTHONPATH=$WT
export TT_BIO_OPENDDE_V2=/home/ttuser/bxf/drop/opendde_v2_rc_bf16.pt
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
mkdir -p "$TT_METAL_CACHE"
cd "$WT" || exit 1
case "$TAG" in */*) RUN="$OUT/$TAG"; LOG="$OUT/$(echo "$TAG" | tr / -)_c${CHIP}.log";; *) RUN="$OUT/${TAG}_c${CHIP}"; LOG="$OUT/${TAG}_c${CHIP}.log";; esac
mkdir -p "$(dirname "$LOG")"
# never start onto a chip another bench still holds
for _ in $(seq 1 540); do
  pgrep -f "[b]ench.py .*--chip $CHIP " > /dev/null || break
  sleep 10
done
MPSARG=""
[ "$MPS" != def ] && MPSARG="--max-parallel-samples $MPS"
echo "=== START $(date -u +%FT%TZ) chip=$CHIP tag=$TAG spec=$SPEC w=$SAMPLES mps=$MPS load=$(cut -d' ' -f1-3 /proc/loadavg) ===" >> "$LOG"
timeout 10800 "$PY" perf/spd/bench.py --model opendde-v2 --out "$RUN" \
    --chip "$CHIP" --arm "$SPEC" --inputs "$INPUTS" --seed 101 --warm "$WARM" --samples "$SAMPLES" \
    $MPSARG --data /home/ttuser/bxf/spd-data "$@" >> "$LOG" 2>&1
rc=$?
echo "=== END $(date -u +%FT%TZ) chip=$CHIP tag=$TAG rc=$rc ===" >> "$LOG"
