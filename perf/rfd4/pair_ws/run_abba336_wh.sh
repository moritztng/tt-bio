#!/usr/bin/env bash
# WH whole-design ONE-cell ONE-chip ABBA (D-rfn-252):
#   A: WH_NORMAL_LEVERS (`pair_block_lofi`)
#   B: WH_NORMAL_LEVERS with `pair_block_lofi` replaced by `pair_block_lofi_h2` (full opt3 c_all stack)
set -euo pipefail
TREE="${1:?tree path}"
OUT="${2:?out dir}"
SPEC="${3:-$TREE/perf/dsfix/fixtures/rfd4_S336.yaml}"
BATCHES="${4:-2}"
CACHE="${CACHE:-/home/ubuntu/spd/bat-lever/cache}"
mkdir -p "$OUT"

export TT_BIO_CACHE="$CACHE" BOLTZ_CACHE="$CACHE" HF_HOME="$CACHE/huggingface"
export TT_METAL_WATCHER_DISABLE=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export PYTHONPATH="$TREE"

LEV_A=""
LEV_B="-pair_block_lofi,+pair_block_lofi_h2"

stamp() { date -u +"%Y-%m-%dT%H:%M:%SZ"; }
echo "$(stamp) chip=${TT_VISIBLE_DEVICES:-?} tree=$TREE out=$OUT spec=$SPEC batches=$BATCHES"

run_leg() {
  local label="$1" lev="$2"
  if [ -f "$OUT/$label.done" ]; then
    echo "$(stamp) [skip] $label"
    return 0
  fi
  echo "$(stamp) [fair] $label start (lev=${lev:-<WH_NORMAL_LEVERS>})"
  if [ -n "$lev" ]; then
    TT_BIO_LEVERS="$lev" python "$TREE/perf/rfd4/fair/run.py" \
      --spec "$SPEC" --weights nvidia/RFD4-Proteina --part wh --shared-box \
      --max-foreign-cores 60 --quiet-timeout 0 \
      --batch 4 --batches "$BATCHES" --seed 1000 --out "$OUT/$label"
  else
    python "$TREE/perf/rfd4/fair/run.py" \
      --spec "$SPEC" --weights nvidia/RFD4-Proteina --part wh --shared-box \
      --max-foreign-cores 60 --quiet-timeout 0 \
      --batch 4 --batches "$BATCHES" --seed 1000 --out "$OUT/$label"
  fi
  local rc=$?
  if [ "$rc" -eq 0 ]; then
    touch "$OUT/$label.done"
  fi
  echo "$(stamp) [fair] $label rc=$rc"
  return "$rc"
}

run_leg "a1" "$LEV_A"
run_leg "b1" "$LEV_B"
run_leg "b2" "$LEV_B"
run_leg "a2" "$LEV_A"
echo "$(stamp) === ABBA336 ALLDONE ==="
