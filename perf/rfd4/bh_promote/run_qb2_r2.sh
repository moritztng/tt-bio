#!/usr/bin/env bash
# rfn-bh-promote round 2 on qb2 (Blackhole p300c, card 0):
# Completes clean unthrottled verification left outside run1_qb2_c2's window:
#   1. Whole-design ABBA at 512 b4 + parity_512.json (check_cifs.py --pair-ref)
#   2. Whole-design ABBA at 256 b32 l16 (clean card 0 clocks >= 1200 MHz)
#   3. Optional T1 diagnostic (t1_ln_nogb, trimul_t1_xn8, trimul_t1_wpair, trimul_t1_gwrp4)
#
# Usage: run_qb2_r2.sh <card> [outdir]
set -euo pipefail
CARD="${1:-0}"
OUT="${2:-/home/ttuser/scratch/rfn-bh-promote/run2_qb2_c${CARD}}"
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
PY="${PY:-/home/ttuser/tt-bio-dev/env/bin/python}"
W="${W:-/home/ttuser/rfd4-bundle}"
INP="${INP:-/home/ttuser/rfn-census/inputs}"
PART="${PART:-p300c-dev}"

mkdir -p "$OUT"
export PATH="$HOME/.local/bin:/home/ttuser/.tenstorrent-venv/bin:/home/ttuser/tt-bio-dev/env/bin:$PATH"
export TT_VISIBLE_DEVICES="$CARD"
export TT_BIO_LEASE_CARDS="$CARD"
export TT_BIO_LEASE_HOLDER="worker:rfn-bh-promote-qb2-r2"
export PYTHONPATH="$ROOT"
export TT_METAL_WATCHER_DISABLE=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export TT_BIO_LEASE_TIMEOUT="${TT_BIO_LEASE_TIMEOUT:-1500}"
unset TT_BIO_LEVERS

stamp() { date -u +"%Y-%m-%dT%H:%M:%SZ"; }
WINDOW_S="${WINDOW_S:-3000}"
DEADLINE="${DEADLINE:-$(( $(date +%s) + WINDOW_S - 120 ))}"
room() { [ $(( DEADLINE - $(date +%s) )) -ge "$1" ]; }

echo "$(stamp) === bh-promote r2 start host=$(hostname) card=$CARD part=$PART root=$ROOT sha=$(cat "$ROOT/TREE_SHA" 2>/dev/null || echo unknown) window_s=$WINDOW_S ==="

"$PY" "$ROOT/perf/rfd4/bh_promote/check_modes.py"
OLD_NORMAL="$("$PY" "$ROOT/perf/rfd4/bh_promote/check_modes.py" --print-old)"
NEW_NORMAL="$("$PY" "$ROOT/perf/rfd4/bh_promote/check_modes.py" --print-new)"

FAIR_BASE=(--weights "$W" --part "$PART" --shared-box --max-foreign-cores 64 --quiet-timeout 0)

run_fair() {
  local label="$1" need_s="$2" fast_flag="$3" levers="$4"; shift 4
  if [ -f "$OUT/$label.done" ]; then echo "$(stamp) [skip done] $label"; return 0; fi
  if ! room "$need_s"; then
    echo "$(stamp) [skip window] $label ($(( DEADLINE - $(date +%s) ))s left < ${need_s}s)"
    return 0
  fi
  local dir="$OUT/$label"
  mkdir -p "$(dirname "$dir")"
  rm -rf "$dir"
  echo "$(stamp) [fair] $label fast=$fast_flag levers=${levers:-<default>}"
  local -a cmd=("$PY" "$ROOT/perf/rfd4/bh_promote/fair_fast.py")
  if [ "$fast_flag" = "1" ]; then cmd+=(--fast); fi
  cmd+=("${FAIR_BASE[@]}" "$@" --out "$dir")
  local rc=0
  if [ -n "$levers" ]; then
    timeout -s INT -k 60 1500 env TT_BIO_LEVERS="$levers" "${cmd[@]}" || rc=$?
  else
    timeout -s INT -k 60 1500 env -u TT_BIO_LEVERS "${cmd[@]}" || rc=$?
  fi
  if [ "$rc" -ne 0 ]; then
    echo "$(stamp) [fair] $label FAILED rc=$rc" >&2
    return "$rc"
  fi
  touch "$OUT/$label.done"
}

# 1. Whole-design ABBA: 512 b4 (old NORMAL_LEVERS vs default BH_NORMAL_LEVERS)
C512=(--spec "$INP/pdl1-512.yaml" --batch 4 --lane-width 4 --batches 1 --max-attempts 2 --seed 1000 --heads-on-card)
run_fair abba512_a1 240 0 "$OLD_NORMAL" "${C512[@]}"
run_fair abba512_b1 200 0 ""            "${C512[@]}"
run_fair abba512_b2 200 0 ""            "${C512[@]}"
run_fair abba512_a2 240 0 "$OLD_NORMAL" "${C512[@]}"

# 2. Whole-design ABBA: 256 b32 l16 (clean card 0 clocks)
C256=(--spec "$INP/pdl1-256.yaml" --batch 32 --lane-width 16 --batches 1 --max-attempts 2 --seed 1000 --heads-on-card)
run_fair abba256_a1 320 0 "$OLD_NORMAL" "${C256[@]}"
run_fair abba256_b1 260 0 ""            "${C256[@]}"
run_fair abba256_b2 260 0 ""            "${C256[@]}"
run_fair abba256_a2 320 0 "$OLD_NORMAL" "${C256[@]}"

# 3. CIF finiteness + 512 A-vs-B parity
SMOKE_DIRS=()
for d in abba512_b1 abba256_b1; do
  [ -d "$OUT/$d" ] && SMOKE_DIRS+=("$OUT/$d")
done
if [ "${#SMOKE_DIRS[@]}" -gt 0 ]; then
  "$PY" "$ROOT/perf/rfd4/bh_promote/check_cifs.py" --dirs "${SMOKE_DIRS[@]}" --out "$OUT/smoke_cifs_r2.json"
fi
if [ -d "$OUT/abba512_b1" ] && [ -d "$OUT/abba512_a1" ]; then
  "$PY" "$ROOT/perf/rfd4/bh_promote/check_cifs.py" --dirs "$OUT/abba512_b1" --pair-ref "$OUT/abba512_a1" --out "$OUT/parity_512.json"
fi

# 4. Optional diagnostic (does not block V6+S3 flip): T1 WH levers opt-in on BH 512/128/256
# Include one control run under the exact same card/window conditions first if room remains.
for lev in t1_ln_nogb trimul_t1_xn8 trimul_t1_wpair trimul_t1_gwrp4; do
  run_fair "diag_${lev}_512" 200 0 "$NEW_NORMAL,$lev" --spec "$INP/pdl1-512.yaml" --batch 4 --lane-width 4 --batches 1 --max-attempts 2 --seed 1000 --heads-on-card
  run_fair "diag_${lev}_128" 240 0 "$NEW_NORMAL,$lev" --spec "$INP/pdl1-128.yaml" --batch 128 --lane-width 64 --batches 1 --max-attempts 2 --seed 1000 --heads-on-card
  run_fair "diag_${lev}_256" 260 0 "$NEW_NORMAL,$lev" --spec "$INP/pdl1-256.yaml" --batch 32 --lane-width 16 --batches 1 --max-attempts 2 --seed 1000 --heads-on-card
done

echo "$(stamp) === bh-promote r2 ALLDONE ==="
