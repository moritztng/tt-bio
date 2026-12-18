#!/usr/bin/env bash
# Run 7: the V6 token stack measured whole-design on the 130-core gate card, after Run 6 lost every
# V6 leg to the PRE_SIGMOID macro collision (fixed upstream in 0ec0062e4d). The Run 6 T1/T2 knob
# sweep is not repeated: all 22 knobs landed inside +-0.5 % of the reference at both cells.
# Base legs are not repeated either: Run 6 measured them on this card today (128 b32 0.78292 dps,
# 256 b8 0.21363 dps); one base re-check runs last as a drift guard.
set -euo pipefail
CARD="${1:-0}"
OUT="${2:-/home/ttuser/scratch/rfn-bh-small/out7}"
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
PY="${PY:-/home/ttuser/tt-bio-dev/env/bin/python}"
W="${W:-/home/ttuser/rfd4-bundle}"
SPEC128="${SPEC128:-/home/ttuser/rfn-census/inputs/pdl1-128.yaml}"
SPEC256="${SPEC256:-/home/ttuser/rfn-census/inputs/pdl1-256.yaml}"

mkdir -p "$OUT"
export PATH="$HOME/.local/bin:/home/ttuser/.tenstorrent-venv/bin:/home/ttuser/tt-bio-dev/env/bin:$PATH"
export TT_VISIBLE_DEVICES="$CARD"
export TT_BIO_LEASE_CARDS="$CARD"
export TT_BIO_LEASE_HOLDER="worker:rfn-bh-small-r7"
export PYTHONPATH="$ROOT"
export TT_METAL_WATCHER_DISABLE=1
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export MKL_NUM_THREADS=4

stamp() { date -u +"%Y-%m-%dT%H:%M:%SZ"; }
# The booked window is shorter than the full leg list, so each leg is skipped when it cannot finish
# inside it; the `.done` markers let the next window pick up exactly where this one stopped.
WINDOW_S="${WINDOW_S:-3000}"
DEADLINE="${DEADLINE:-$(( $(date +%s) + WINDOW_S - 180 ))}"
LEG_S="${LEG_S:-600}"
room() { [ $(( DEADLINE - $(date +%s) )) -ge "$1" ]; }
echo "$(stamp) === Run 7 start host=$(hostname) card=$CARD sha=$(git -C "$ROOT" rev-parse --short HEAD 2>/dev/null || echo synced) load=$(cut -d' ' -f1-3 /proc/loadavg) ==="

COMMON_ENV=(TT_BIO_T2_SBW=4 TT_BIO_T2_LN_FUSED=3 TT_BIO_T2_ZW=1 TT_BIO_T1_LN_FUSED=3 TT_BIO_T1_LN_BATCH=0 TT_BIO_T1_GATH_WR=1)
V6_TOK="+tok_exact_clean,+tok_cond_bcast,+tok_qkvg_packed,+tok_attn_mask_fused,+tok_rms_adaln_packed,+tok_min_mm_f16,+tok_mm2d"
V6_LOFI="+pair_block_lofi,+trimul_t2pk,+trimul_t2_psig,+trimul_ln_fused,+trimul_t1b8_near,+trimul_t1_lofi"
V5_LOFI="+pair_block_lofi,+trimul_t2pk,+trimul_t2_psig,+trimul_ln_fused,+trimul_t1b8_near,+trimul_t1_lofi,+tok_exact_clean,+tok_mm2d,+tok_rms_adaln"

PART="${PART:-p150a-dev}"
FAIR128=(--spec "$SPEC128" --weights "$W" --part "$PART" --batches 3 --shared-box --max-foreign-cores 64 --quiet-timeout 0)
FAIR256=(--spec "$SPEC256" --weights "$W" --part "$PART" --batches 3 --shared-box --max-foreign-cores 64 --quiet-timeout 0)

run_fair() {
  local label="$1"; shift
  local -a envs=()
  while [ "$#" -gt 0 ] && [ "$1" != "--" ]; do envs+=("$1"); shift; done
  [ "$#" -gt 0 ] && shift
  if [ -f "$OUT/$label.done" ]; then echo "$(stamp) [skip done] $label"; return 0; fi
  if ! room "$LEG_S"; then echo "$(stamp) [skip window] $label, $(( DEADLINE - $(date +%s) ))s left"; return 0; fi
  echo "$(stamp) [fair] $label"
  timeout -s INT -k 60 900 env "${envs[@]}" "$PY" "$ROOT/perf/rfd4/fair/run.py" "$@" \
    && touch "$OUT/$label.done" || echo "$(stamp) [fair] $label WARN rc=$?"
}

# Paired, highest value first: a cell's V6 leg and its Dec 2 main base run back to back on this
# card, so the ratio never crosses cards. 256 b16 is 2.2 % from 3.00x, 128 b64 is 13 % away.
run_fair "256_b16_v6" "${COMMON_ENV[@]}" TT_BIO_LEVERS="${V6_LOFI},${V6_TOK}" \
  -- "${FAIR256[@]}" --batch 16 --lane-width 16 --heads-on-card --out "$OUT/fair_256_b16_v6"
run_fair "256_b8_base" -- "${FAIR256[@]}" --batch 8 --lane-width 8 --out "$OUT/fair_256_b8_base"
run_fair "128_b64_v6" "${COMMON_ENV[@]}" TT_BIO_LEVERS="${V6_LOFI},${V6_TOK}" \
  -- "${FAIR128[@]}" --batch 64 --lane-width 64 --heads-on-card --out "$OUT/fair_128_b64_v6"
run_fair "128_b32_base" -- "${FAIR128[@]}" --batch 32 --lane-width 32 --out "$OUT/fair_128_b32_base"
# V5 on the same card isolates what Wave v5 -> v6 on the token track is worth whole-design.
run_fair "256_b16_v5" "${COMMON_ENV[@]}" TT_BIO_LEVERS="${V5_LOFI}" \
  -- "${FAIR256[@]}" --batch 16 --lane-width 16 --heads-on-card --out "$OUT/fair_256_b16_v5"
run_fair "128_b64_v5" "${COMMON_ENV[@]}" TT_BIO_LEVERS="${V5_LOFI}" \
  -- "${FAIR128[@]}" --batch 64 --lane-width 64 --heads-on-card --out "$OUT/fair_128_b64_v5"
# Wider batch, where the card has the L1 for it.
run_fair "256_b32_v6" "${COMMON_ENV[@]}" TT_BIO_LEVERS="${V6_LOFI},${V6_TOK}" \
  -- "${FAIR256[@]}" --batch 32 --lane-width 32 --heads-on-card --out "$OUT/fair_256_b32_v6"
run_fair "128_b128_v6" "${COMMON_ENV[@]}" TT_BIO_LEVERS="${V6_LOFI},${V6_TOK}" \
  -- "${FAIR128[@]}" --batch 128 --lane-width 128 --heads-on-card --out "$OUT/fair_128_b128_v6"

# Host/dispatch decomposition of the 10-14 % whole-design gap over the traced trunk.
room 700 && echo "$(stamp) [gap_diag] 128 b64 eager" && \
timeout -s INT -k 60 600 env "${COMMON_ENV[@]}" "$PY" "$ROOT/perf/rfd4/g2small/gap_diag.py" \
  --spec "$SPEC128" --weights "$W" --batch 64 --levers "${V6_LOFI},${V6_TOK}" --heads-on-card \
  --out "$OUT/gap_128_b64_eager.json" || echo "$(stamp) [gap_diag] 128_b64_eager WARN rc=$?"
room 700 && echo "$(stamp) [gap_diag] 256 b16 eager" && \
timeout -s INT -k 60 600 env "${COMMON_ENV[@]}" "$PY" "$ROOT/perf/rfd4/g2small/gap_diag.py" \
  --spec "$SPEC256" --weights "$W" --batch 16 --levers "${V6_LOFI},${V6_TOK}" --heads-on-card \
  --out "$OUT/gap_256_b16_eager.json" || echo "$(stamp) [gap_diag] 256_b16_eager WARN rc=$?"

echo "$(stamp) === Run 7 ALLDONE ==="
