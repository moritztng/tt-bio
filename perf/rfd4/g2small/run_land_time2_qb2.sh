#!/usr/bin/env bash
# Landing re-time 2 on qb2 (rfn-bh-land, D-rfn-258 / D-rfn-252):
# qb1 went dark 21:46Z and rebooted without /dev/tenstorrent. This runs both G2 cells
# (256 b32 l16 and 128 b64) in consecutive A/B/B/A order (ship vs keepacc) plus in-window
# base anchors (256 b8 base, 128 b32 base) on one qb2 p300c card, sampling AICLK during
# every fold. Numbers from qb1 and qb2 are never mixed inside one comparison.
#
# Usage: run_land_time2_qb2.sh <card> [outdir]
set -euo pipefail
CARD="${1:-1}"
OUT="${2:-/home/ttuser/scratch/rfn-bh-land/time2_qb2}"
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
PY="${PY:-/home/ttuser/tt-bio-dev/env/bin/python}"
W="${W:-/home/ttuser/rfd4-bundle}"
SPEC128="${SPEC128:-/home/ttuser/rfn-census/inputs/pdl1-128.yaml}"
SPEC256="${SPEC256:-/home/ttuser/rfn-census/inputs/pdl1-256.yaml}"
PART="${PART:-p300c-dev}"

mkdir -p "$OUT"
export PATH="$HOME/.local/bin:/home/ttuser/.tenstorrent-venv/bin:/home/ttuser/tt-bio-dev/env/bin:$PATH"
export TT_VISIBLE_DEVICES="$CARD"
export TT_BIO_LEASE_CARDS="$CARD"
export TT_BIO_LEASE_HOLDER="worker:rfn-bh-land-time2-qb2"
export PYTHONPATH="$ROOT"
export TT_METAL_WATCHER_DISABLE=1
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export MKL_NUM_THREADS=4
export TT_BIO_LEASE_TIMEOUT="${TT_BIO_LEASE_TIMEOUT:-1500}"

stamp() { date -u +"%Y-%m-%dT%H:%M:%SZ"; }
WINDOW_S="${WINDOW_S:-4200}"
DEADLINE="${DEADLINE:-$(( $(date +%s) + WINDOW_S - 90 ))}"
room() { [ $(( DEADLINE - $(date +%s) )) -ge "$1" ]; }
echo "$(stamp) === Landing re-time 2 (qb2) start host=$(hostname) card=$CARD part=$PART load=$(cut -d" " -f1-3 /proc/loadavg) ==="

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

# 256 ABBA first (kill line is on 256 b32), then in-window 256 base anchor.
run_fair "256_b32_l16_ship_a1" 550 "${SHIP256[@]}" \
  -- "${FAIR256[@]}" --batch 32 --lane-width 16 --heads-on-card --out "$OUT/fair_256_b32_l16_ship_a1"
run_fair "256_b32_l16_keepacc_b1" 550 "${KA256[@]}" \
  -- "${FAIR256[@]}" --batch 32 --lane-width 16 --heads-on-card --out "$OUT/fair_256_b32_l16_keepacc_b1"
run_fair "256_b32_l16_keepacc_b2" 550 "${KA256[@]}" \
  -- "${FAIR256[@]}" --batch 32 --lane-width 16 --heads-on-card --out "$OUT/fair_256_b32_l16_keepacc_b2"
run_fair "256_b32_l16_ship_a2" 550 "${SHIP256[@]}" \
  -- "${FAIR256[@]}" --batch 32 --lane-width 16 --heads-on-card --out "$OUT/fair_256_b32_l16_ship_a2"
run_fair "256_b8_base" 350 \
  -- "${FAIR256[@]}" --batch 8 --lane-width 8 --out "$OUT/fair_256_b8_base"

# 128 ABBA + in-window 128 base anchor.
run_fair "128_b64_ship_a1" 300 "${SHIP128[@]}" \
  -- "${FAIR128[@]}" --batch 64 --lane-width 64 --heads-on-card --out "$OUT/fair_128_b64_ship_a1"
run_fair "128_b64_keepacc_b1" 300 "${KA128[@]}" \
  -- "${FAIR128[@]}" --batch 64 --lane-width 64 --heads-on-card --out "$OUT/fair_128_b64_keepacc_b1"
run_fair "128_b64_keepacc_b2" 300 "${KA128[@]}" \
  -- "${FAIR128[@]}" --batch 64 --lane-width 64 --heads-on-card --out "$OUT/fair_128_b64_keepacc_b2"
run_fair "128_b64_ship_a2" 300 "${SHIP128[@]}" \
  -- "${FAIR128[@]}" --batch 64 --lane-width 64 --heads-on-card --out "$OUT/fair_128_b64_ship_a2"
run_fair "128_b32_base" 240 \
  -- "${FAIR128[@]}" --batch 32 --lane-width 32 --out "$OUT/fair_128_b32_base"

echo "$(stamp) === Landing re-time 2 (qb2) ALLDONE ==="
