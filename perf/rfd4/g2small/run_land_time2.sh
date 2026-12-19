#!/usr/bin/env bash
# Landing re-time 2 (rfn-bh-land): the same G2 cells after the Blackhole (8, 12) fused-T2-LayerNorm
# enablement was restored to the landing tree.
#
# Run 1 (time1) read 256 b32 l16 at 2.859x, under the 2.95x kill line, while rfn-bh-small read 3.02x
# on three independent runs. The landing merge took tt_bio/trimul_tail.py whole from main, which never
# carried the branch's Blackhole arm of the fused tail LayerNorm, so on BH (8, 12) the batched/fused
# LN simply never armed here. The three Blackhole-only guards are back (T2 z-on-reader, the kt > 4
# early return, and the sbw = 4 subblock pick); Wormhole's path is untouched. This re-times the two
# decisive cells plus one base anchor in a fresh window on the same card.
#
# Arms, G2 per-dollar conversion from the census base pair:
#   128 tokens: ratio = dps * 2.6200   (0.79008 dps = 2.070x)
#   256 tokens: ratio = dps * 10.128   (0.21872 dps = 2.215x), kill line 2.95x = 0.29128 dps
#
# Usage: run_land_time2.sh <card> [outdir]
set -euo pipefail
CARD="${1:-3}"
OUT="${2:-/home/ttuser/scratch/rfn-bh-land/time2}"
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
PY="${PY:-/home/ttuser/tt-bio-dev/env/bin/python}"
W="${W:-/home/ttuser/rfd4-bundle}"
SPEC128="${SPEC128:-/home/ttuser/rfn-census/inputs/pdl1-128.yaml}"
SPEC256="${SPEC256:-/home/ttuser/rfn-census/inputs/pdl1-256.yaml}"
PART="${PART:-p150a-dev}"

mkdir -p "$OUT"
export PATH="$HOME/.local/bin:/home/ttuser/.tenstorrent-venv/bin:/home/ttuser/tt-bio-dev/env/bin:$PATH"
export TT_VISIBLE_DEVICES="$CARD"
export TT_BIO_LEASE_CARDS="$CARD"
export TT_BIO_LEASE_HOLDER="worker:rfn-bh-land-time2"
export PYTHONPATH="$ROOT"
export TT_METAL_WATCHER_DISABLE=1
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export MKL_NUM_THREADS=4
export TT_BIO_LEASE_TIMEOUT="${TT_BIO_LEASE_TIMEOUT:-1500}"

stamp() { date -u +"%Y-%m-%dT%H:%M:%SZ"; }
WINDOW_S="${WINDOW_S:-2700}"
DEADLINE="${DEADLINE:-$(( $(date +%s) + WINDOW_S - 90 ))}"
room() { [ $(( DEADLINE - $(date +%s) )) -ge "$1" ]; }
echo "$(stamp) === Landing re-time 2 start host=$(hostname) card=$CARD part=$PART load=$(cut -d' ' -f1-3 /proc/loadavg) ==="

WC128="${WC128:-1,1}"
WC256="${WC256:-1,1}"
WFL="${WFL:-1}"

V6_TOK="+tok_exact_clean,+tok_cond_bcast,+tok_qkvg_packed,+tok_attn_mask_fused,+tok_rms_adaln_packed,+tok_min_mm_f16,+tok_mm2d"
V6="+pair_block_lofi,+trimul_t2pk,+trimul_t2_psig,+trimul_ln_fused,+trimul_t1b8_near,+trimul_t1_lofi,${V6_TOK}"

FAIR128=(--spec "$SPEC128" --weights "$W" --part "$PART" --batches 3 --shared-box --max-foreign-cores 64 --quiet-timeout 0)
FAIR256=(--spec "$SPEC256" --weights "$W" --part "$PART" --batches 3 --shared-box --max-foreign-cores 64 --quiet-timeout 0)

run_fair() {
  local label="$1" need_s="$2"; shift 2
  local -a envs=()
  while [ "$#" -gt 0 ] && [ "$1" != "--" ]; do envs+=("$1"); shift; done
  [ "$#" -gt 0 ] && shift
  if [ -f "$OUT/$label.done" ]; then echo "$(stamp) [skip done] $label"; return 0; fi
  if ! room "$need_s"; then echo "$(stamp) [skip window] $label, $(( DEADLINE - $(date +%s) ))s left"; return 0; fi
  echo "$(stamp) [fair] $label"
  timeout -s INT -k 60 1800 env "${envs[@]}" "$PY" "$ROOT/perf/rfd4/fair/run.py" "$@" \
    && touch "$OUT/$label.done" || echo "$(stamp) [fair] $label WARN rc=$?"
}

SHIP128=(TT_BIO_LEVERS="$V6" TT_BIO_BRES_WC="$WC128" TT_BIO_OR_WFL="$WFL" TT_BIO_TOK_MIN_MM_BH=0)
KA128=(TT_BIO_LEVERS="$V6" TT_BIO_BRES_WC="$WC128" TT_BIO_OR_WFL="$WFL" TT_BIO_TOK_MIN_MM_BH=1 TT_BIO_TOK_MIN_MM_BH_KEEPACC=1)
SHIP256=(TT_BIO_LEVERS="$V6" TT_BIO_BRES_WC="$WC256" TT_BIO_OR_WFL="$WFL" TT_BIO_TOK_MIN_MM_BH=0)
KA256=(TT_BIO_LEVERS="$V6" TT_BIO_BRES_WC="$WC256" TT_BIO_OR_WFL="$WFL" TT_BIO_TOK_MIN_MM_BH=1 TT_BIO_TOK_MIN_MM_BH_KEEPACC=1)

# 256 first: the kill line is written on it.
run_fair "256_b32_l16_keepacc" 700 "${KA256[@]}" \
  -- "${FAIR256[@]}" --batch 32 --lane-width 16 --heads-on-card --out "$OUT/fair_256_b32_l16_keepacc"
run_fair "256_b32_l16_ship" 700 "${SHIP256[@]}" \
  -- "${FAIR256[@]}" --batch 32 --lane-width 16 --heads-on-card --out "$OUT/fair_256_b32_l16_ship"
run_fair "256_b8_base" 500 \
  -- "${FAIR256[@]}" --batch 8 --lane-width 8 --out "$OUT/fair_256_b8_base"
run_fair "128_b64_keepacc" 330 "${KA128[@]}" \
  -- "${FAIR128[@]}" --batch 64 --lane-width 64 --heads-on-card --out "$OUT/fair_128_b64_keepacc"
run_fair "128_b64_ship" 330 "${SHIP128[@]}" \
  -- "${FAIR128[@]}" --batch 64 --lane-width 64 --heads-on-card --out "$OUT/fair_128_b64_ship"

echo "$(stamp) === Landing re-time 2 ALLDONE ==="
