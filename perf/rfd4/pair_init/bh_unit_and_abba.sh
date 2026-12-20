#!/usr/bin/env bash
# qb2 (Blackhole p300c) unit test + microbench + whole-design 512 b16 ABBA for rfd4_pair_init.
set -euo pipefail
MODE="${1:-unit}"
CARD="${2:-3}"
OUT="${3:-/home/ttuser/scratch/rfn-pair-init/${MODE}_qb2_c${CARD}}"
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
PY="/home/ttuser/tt-bio-dev/env/bin/python"
W="/home/ttuser/rfd4-bundle"
SPEC512="/home/ttuser/rfn-census/inputs/pdl1-512.yaml"
PART="${PART:-p300c-dev}"

mkdir -p "$OUT"
export PATH="$HOME/.local/bin:/home/ttuser/.tenstorrent-venv/bin:/home/ttuser/tt-bio-dev/env/bin:$PATH"
export TT_VISIBLE_DEVICES="$CARD"
export TT_BIO_LEASE_CARDS="$CARD"
export TT_BIO_LEASE_HOLDER="worker:rfn-pair-init-${MODE}"
export PYTHONPATH="$ROOT"
export TT_METAL_WATCHER_DISABLE=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export TT_BIO_LEASE_TIMEOUT="${TT_BIO_LEASE_TIMEOUT:-1200}"

echo "$(date -u +%FT%TZ) === rfn-pair-init $MODE start host=$(hostname) card=$CARD tree=$(cat "$ROOT/TREE_SHA" 2>/dev/null) ==="
if [ "$MODE" = unit ]; then
  timeout 600 "$PY" "$ROOT/perf/rfd4/pair_init/unit_test.py" 2>&1 | tee "$OUT/unit.log"
  exit "${PIPESTATUS[0]}"
fi

# Whole-design ABBA at 512 b16 (1 batch, 1 attempt, seed 1000, clock sampled during fold by fair/run.py).
ARMS="base new new base"
i=0
for arm in $ARMS; do
  i=$((i + 1))
  d="$OUT/r${i}-${arm}"
  rm -rf "$d"; mkdir -p "$d"
  if [ "$arm" = new ]; then
    LV="+rfd4_pair_init"
  else
    LV=""
  fi
  echo "$(date -u +%FT%TZ) [abba] r${i}-${arm} levers='$LV'" | tee -a "$OUT/abba.log"
  if [ -n "$LV" ]; then
    env TT_BIO_LEVERS="$LV" timeout 900 "$PY" "$ROOT/perf/rfd4/fair/run.py" \
      --spec "$SPEC512" --weights "$W" --part "$PART" --shared-box --max-foreign-cores 64 \
      --batch 16 --batches 1 --max-attempts 1 --seed 1000 --quiet-timeout 0 --out "$d" 2>&1 | tee "$d/run.log"
  else
    env -u TT_BIO_LEVERS timeout 900 "$PY" "$ROOT/perf/rfd4/fair/run.py" \
      --spec "$SPEC512" --weights "$W" --part "$PART" --shared-box --max-foreign-cores 64 \
      --batch 16 --batches 1 --max-attempts 1 --seed 1000 --quiet-timeout 0 --out "$d" 2>&1 | tee "$d/run.log"
  fi
done
echo "$(date -u +%FT%TZ) === rfn-pair-init $MODE done ==="
