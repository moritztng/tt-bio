#!/usr/bin/env bash
# WH 336 b4 n=32 binder grade: `WH_NORMAL_LEVERS` (base) vs `-pair_block_lofi,+pair_block_lofi_h2` (lofi_h2).
# Resumable per leg (`--resume`), runs as ONE pool job (respects 1 job/row cap on .108).
# Seeds 1000 (1010..1013, 16 designs) and 1100 (1110..1113, 16 designs) = 32 designs/arm.
set -euo pipefail
TREE="${1:?tree path}"
OUT="${2:?out dir}"
SPEC="${3:-$TREE/perf/dsfix/fixtures/rfd4_S336.yaml}"
CACHE="${CACHE:-/home/ubuntu/spd/bat-lever/cache}"

grep -q 'pair_block_lofi_h2' "$TREE/tt_bio/rfd4/trunk.py" || {
  echo "ERROR: $TREE/tt_bio/rfd4/trunk.py missing pair_block_lofi_h2" >&2
  exit 2
}

mkdir -p "$OUT"
export TT_BIO_CACHE="$CACHE" BOLTZ_CACHE="$CACHE" HF_HOME="$CACHE/huggingface"
export TT_METAL_WATCHER_DISABLE=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export PYTHONPATH="$TREE"

stamp() { date -u +"%Y-%m-%dT%H:%M:%SZ"; }
echo "$(stamp) chip=${CHIP:-${TT_VISIBLE_DEVICES:-?}} tree=$TREE out=$OUT spec=$SPEC"

run_leg() {
  local name="$1" seed="$2" lev="$3"
  local d="$OUT/$name"
  if [ -f "$d/done" ]; then
    echo "$(stamp) [skip] $name"
    return 0
  fi
  mkdir -p "$d"
  echo "$(stamp) [grade] $name seed=$seed lev=${lev:-<WH_NORMAL_LEVERS>}"
  local cmd=(python "$TREE/perf/rfd4/fair/run.py"
    --spec "$SPEC" --weights nvidia/RFD4-Proteina --part wh --shared-box
    --max-foreign-cores 60 --quiet-timeout 0
    --batch 4 --batches 4 --max-attempts 4 --seed "$seed" --resume --out "$d")
  if [ -n "$lev" ]; then
    TT_BIO_LEVERS="$lev" "${cmd[@]}"
  else
    "${cmd[@]}"
  fi
  local rc=$?
  if [ "$rc" -eq 0 ]; then
    echo "${CHIP:-${TT_VISIBLE_DEVICES:-?}}" > "$d/chip"
    touch "$d/done"
  fi
  echo "$(stamp) [grade] $name rc=$rc"
  return "$rc"
}

run_leg "lofi_h2-a" 1000 "-pair_block_lofi,+pair_block_lofi_h2"
run_leg "base-a"    1000 ""
run_leg "base-b"    1100 ""
run_leg "lofi_h2-b" 1100 "-pair_block_lofi,+pair_block_lofi_h2"
echo "$(stamp) === GRADE_WH336 ALLDONE ==="
