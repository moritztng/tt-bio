#!/usr/bin/env bash
# Mol-1 Blackhole grade leg (bxf-mol1). One arm x one input set on one chip of Galaxy .33.
#
# CLAIM GATE: .33 chips are dispatched by galaxy-fill (run_chip2.sh, refilled every ~10 min). A leg
# started on a chip that already carries a process dies in the device open, so this script refuses a
# claimed chip, or waits for it with WAIT_MIN. Four legs were lost this way on 2026-12-19.
# The metal cache is the queue's tree-local one, so a leg reuses the JIT kernels already compiled there.
#
# Usage: fastgrade.sh <chip> <label> <arm-spec> <inputs-csv> <warm> [seed]
#   TREE=<path>     tree to run from (default the landing tree; a grade pair must share one tree)
#   WAIT_MIN=<n>    wait up to n minutes for the chip to come free (default 0 = refuse)
set -u
CHIP="$1"; LABEL="$2"; ARM="$3"; INPUTS="$4"; WARM="$5"; SEED="${6:-101}"
NAME="${ARM%%:*}"
TREE=${TREE:-/home/ttuser/bxf/bxf-mol1-l3land}
WAIT_MIN=${WAIT_MIN:-0}
OUT=$TREE/artifacts/bxf-mol1/$LABEL
CHIPOWN=/home/ttuser/bxf/galaxy-fill/chipown.py
mkdir -p "$OUT"

claimed() { case " $(python3 "$CHIPOWN" claimed 2>/dev/null) " in *" $CHIP "*) return 0;; *) return 1;; esac; }
for ((i = 0; i < WAIT_MIN * 2; i++)); do claimed || break; sleep 30; done
if claimed; then
  echo "=== $LABEL REFUSED $(date -u +%FT%TZ): chip $CHIP is claimed ===" >> "$OUT/run.log"
  exit 3
fi

export TT_BIO_CACHE=/home/ttuser/bzg/cache BOLTZ_CACHE=/home/ttuser/bzg/cache
export HUGGINGFACE_HUB_CACHE=/home/ttuser/bzg/cache/hf
export TT_BIO_OPENDDE_V2=/home/ttuser/bxf/drop/opendde_v2_rc_bf16.pt
export TT_METAL_CACHE=$TREE/.metal-cache-c$CHIP
export TT_VISIBLE_DEVICES=$CHIP TT_BIO_LEASE_CARDS=$CHIP TT_BIO_LEASE_HOLDER=worker:bxf-mol1
export PYTHONPATH=$TREE
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
mkdir -p "$TT_METAL_CACHE"
cd "$TREE" || exit 2
echo "=== $LABEL START $(date -u +%FT%TZ) chip $CHIP sha=$(git rev-parse --short HEAD) arm=$NAME seed=$SEED warm=$WARM ===" >> "$OUT/run.log"
timeout 14400 /home/ttuser/bzg/env/bin/python3 perf/spd/bench.py --model mol1 \
  --out "$OUT/$NAME" --chip "$CHIP" --arm "$ARM" --inputs "$INPUTS" \
  --seed "$SEED" --warm "$WARM" --data /home/ttuser/bxf/spd-data > "$OUT/$NAME.log" 2>&1
rc=$?
echo "=== $LABEL DONE rc=$rc folds=$(wc -l < "$OUT/$NAME/bench.jsonl" 2>/dev/null || echo 0) $(date -u +%FT%TZ) ===" >> "$OUT/run.log"
exit $rc
