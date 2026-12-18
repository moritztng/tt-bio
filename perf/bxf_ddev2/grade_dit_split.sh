#!/usr/bin/env bash
# bxf-ddev2: the repaired-arm two-set grade (ruling 1218l item 2), split across chips.
# Same protocol as grade_dit_33.sh (--samples 5, shipped cap, seeds from 101, --warm 3) but each
# leg takes a SUBSET of the complex list, so one arm can be spread over several chips. grade.py
# rglobs bench.jsonl, so the per-chip subdirs under one arm dir pool into one grade with no
# re-scoring change.
# Usage: grade_dit_split.sh <chip> <s11-base|s11-dit|s512-base|s512-dit> <inputs-csv>
set -u
CHIP=$1 ARM=$2 IN=$3
WT=/home/ttuser/bxf/ddev2-ditact
CACHE_TREE=/home/ttuser/bxf/bxf-ddev2-xn8
PY=/home/ttuser/bzg/env/bin/python3
G=$WT/artifacts/bxf-ddev2/grade_dit
mkdir -p "$G"
export TT_VISIBLE_DEVICES=$CHIP TT_BIO_LEASE_CARDS=$CHIP TT_BIO_LEASE_HOLDER=worker:bxf-ddev2
export TT_BIO_CACHE=/home/ttuser/bzg/cache BOLTZ_CACHE=/home/ttuser/bzg/cache
export TT_METAL_CACHE=$CACHE_TREE/.metal-cache-c$CHIP PYTHONPATH=$WT
export TT_BIO_OPENDDE_V2=/home/ttuser/bxf/drop/opendde_v2_rc_bf16.pt
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
mkdir -p "$TT_METAL_CACHE"
DITL1="+dit_act_l1+dit_act_l1_tok+dit_cond_l1+dit_cond_l1_b1"
case "$ARM" in
  *-base) SPEC="fastbase:fast" ;;
  *-dit)  SPEC="fastdit:fast:L=${DITL1}" ;;
  *) echo "bad arm: $ARM" >&2; exit 2 ;;
esac
cd "$WT" || exit 1
L="$G/$ARM-c$CHIP.log"
for _ in $(seq 1 1080); do
  pgrep -f "[b]ench.py .*--chip $CHIP " > /dev/null || break
  sleep 10
done
echo "=== START $(date -u +%FT%TZ) chip=$CHIP arm=$ARM inputs=$IN ===" >> "$L"
timeout 28800 "$PY" perf/spd/bench.py --model opendde-v2 --out "$G/$ARM/c$CHIP" --chip "$CHIP" \
    --arm "$SPEC" --inputs "$IN" --seed 101 --warm 3 --samples 5 \
    --data /home/ttuser/bxf/spd-data >> "$L" 2>&1
rc=$?   # before any command substitution
echo "=== END $(date -u +%FT%TZ) rc=$rc chip=$CHIP arm=$ARM ===" >> "$L"
