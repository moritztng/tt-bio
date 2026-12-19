#!/usr/bin/env bash
# bxf-of3 on .33: is the MSA module's per-target spread COMPILE or COMPUTE?
#
# The served stage split (artifacts/bxf-of3/trunkdetail) reads trunk.msa_module at 6.13 s on
# 28VJ_512 (3388 MSA rows) and 1.95 s on 9LLG_512 (7171 rows) -- twice the rows, a third of the
# time -- so depth does not explain the spread. Every fold of a queue of distinct targets clears
# the ttnn program cache, so each fold recompiles, and 28VJ is also the target that gained most
# when the cache was held (12.602 -> 7.733 s). This lane separates the two: the SAME bracketed
# stage split, A/B/B/A in one lane on one chip, clear armed vs cache held.
#
# Usage: of3_trunkstage_ab.sh <chip> <fast|normal>
set -u
CHIP=$1 MODE=$2
IN=28VJ_512,9DBP_512,9HL2_512,9LLG_512,9LV4_512,9PCQ_512
B=/home/ttuser/bxf; T=$B/bxf-of3; PY=/home/ttuser/bzg/env/bin/python3
O=$T/artifacts/bxf-of3/trunkstage; mkdir -p $O; L=$O/c$CHIP-$MODE.log
export TT_VISIBLE_DEVICES=$CHIP TT_BIO_LEASE_CARDS=$CHIP TT_BIO_LEASE_HOLDER=worker:bxf-of3
export TT_BIO_CACHE=/home/ttuser/bzg/cache BOLTZ_CACHE=/home/ttuser/bzg/cache
export TT_METAL_CACHE=$T/.metal-cache-c$CHIP PYTHONPATH=$T OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
F=""; [ "$MODE" = fast ] && F=--fast
cd "$T"
for leg in a1 b1 b2 a2; do
  H=""; case $leg in b1|b2) H=--no-cache-clear;; esac
  echo "$(date -u +%FT%TZ) chip $CHIP $MODE leg $leg hold=${H:-no} load=$(cut -d' ' -f1-3 /proc/loadavg)" >> "$L"
  timeout 3600 $PY "$T/perf/bxf_of3/served_timeline.py" --tree "$T" --data "$B/spd-data" $F $H \
    --samples 1 --inputs "$IN" --out "$O/$MODE-$leg.json" > "$O/$MODE-$leg.out" 2>&1
  rc=$?; echo "$(date -u +%FT%TZ) leg $leg rc=$rc" >> "$L"
done
echo "$(date -u +%FT%TZ) TRUNKSTAGE LANE DONE" >> "$L"
