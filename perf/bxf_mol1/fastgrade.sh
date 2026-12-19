#!/usr/bin/env bash
# Mol-1 Blackhole fast-mode grade leg (bxf-mol1). One arm x one input set on one chip.
# The landing makes normal mode (40.6 s) faster than --fast (48.3 s); arming MOL1_BH_L3 in
# fast mode prices at 1.2198x clock-adjusted and owes a two-set grade before it can be armed.
# Usage: fastgrade.sh <chip> <label> <arm-spec> <inputs-csv> <warm> [seed]
set -u
CHIP="$1"; LABEL="$2"; ARM="$3"; INPUTS="$4"; WARM="$5"; SEED="${6:-101}"
NAME="${ARM%%:*}"
TREE=/home/ttuser/bxf/bxf-mol1-l3land
OUT=/home/ttuser/bxf/bxf-mol1-v3/artifacts/bxf-mol1/$LABEL
mkdir -p "$OUT"
export TT_BIO_CACHE=/home/ttuser/bzg/cache BOLTZ_CACHE=/home/ttuser/bzg/cache
export TT_METAL_CACHE=/home/ttuser/bzg/metal-cache-c$CHIP
export TT_VISIBLE_DEVICES=$CHIP TT_BIO_LEASE_CARDS=$CHIP TT_BIO_LEASE_HOLDER=worker:bxf-mol1
export PYTHONPATH=$TREE
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
cd "$TREE" || exit 2
echo "=== $LABEL START $(date -u +%FT%TZ) chip $CHIP sha=$(git rev-parse --short HEAD) arm=$NAME seed=$SEED warm=$WARM ===" >> "$OUT/run.log"
timeout 14400 /home/ttuser/bzg/env/bin/python3 perf/spd/bench.py --model mol1 \
  --out "$OUT/$NAME" --chip "$CHIP" --arm "$ARM" --inputs "$INPUTS" \
  --seed "$SEED" --warm "$WARM" --data /home/ttuser/bxf/spd-data > "$OUT/$NAME.log" 2>&1
rc=$?
echo "=== $LABEL DONE rc=$rc folds=$(wc -l < "$OUT/$NAME/bench.jsonl" 2>/dev/null || echo 0) $(date -u +%FT%TZ) ===" >> "$OUT/run.log"
