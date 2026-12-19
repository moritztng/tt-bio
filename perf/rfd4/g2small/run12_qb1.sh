#!/usr/bin/env bash
# Run 12: the keepacc ABBA Run 11 could not run, plus the 256 arm its window cut.
#
# Run 11's keepacc legs died on TT_FATAL (subblock_h * subblock_w <= max_dest_volume): every BH
# block entry was measured with f16 destination accumulation, where DEST holds 8 tiles, and
# keeping fp32 halves that to 4. `_TOK_MIN_MM_BH_KEEPACC` is now Run 9's MEASURED fp32 table --
# (24, 12) at 108.3 us vs 312 us of ops.linear, (24, 96) at 320.2 vs 339.2 -- with every other
# shape back on the Wormhole blocks, and `_dest_subblock` clamps any future entry that does not
# fit DEST. Predicted -9.6 ms/step at 128, about +1.1 %.
#
# Arms, decisive first (D-rfn-249 grades the ABBA at the 0.5 % line):
#   - 128 b32 base (anchor, fixes the G2 denominator in-window)
#   - 128 b128 l64 V6 + bmm_wc + OR_WFL          (A)
#   - 128 b128 l64 the same + keepacc            (B, B)
#   - 128 b128 l64 V6 + bmm_wc + OR_WFL          (A)
#   - 256 b32 l16 V6 + bmm_wc + OR_WFL           (the arm Run 11's window cut)
#   - 128 b192 l64 the same + keepacc            (the high-water arm, if the window holds)
set -euo pipefail
CARD="${1:-3}"
OUT="${2:-/home/ttuser/scratch/rfn-bh-small/out12}"
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
PY="${PY:-/home/ttuser/tt-bio-dev/env/bin/python}"
W="${W:-/home/ttuser/rfd4-bundle}"
SPEC128="${SPEC128:-/home/ttuser/rfn-census/inputs/pdl1-128.yaml}"
SPEC256="${SPEC256:-/home/ttuser/rfn-census/inputs/pdl1-256.yaml}"

mkdir -p "$OUT"
export PATH="$HOME/.local/bin:/home/ttuser/.tenstorrent-venv/bin:/home/ttuser/tt-bio-dev/env/bin:$PATH"
export TT_VISIBLE_DEVICES="$CARD"
export TT_BIO_LEASE_CARDS="$CARD"
export TT_BIO_LEASE_HOLDER="worker:rfn-bh-small-r12"
export PYTHONPATH="$ROOT"
export TT_METAL_WATCHER_DISABLE=1
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export MKL_NUM_THREADS=4
export TT_BIO_LEASE_TIMEOUT="${TT_BIO_LEASE_TIMEOUT:-1500}"

stamp() { date -u +"%Y-%m-%dT%H:%M:%SZ"; }
WINDOW_S="${WINDOW_S:-3600}"
DEADLINE="${DEADLINE:-$(( $(date +%s) + WINDOW_S - 90 ))}"
room() { [ $(( DEADLINE - $(date +%s) )) -ge "$1" ]; }
echo "$(stamp) === Run 12 start host=$(hostname) card=$CARD load=$(cut -d' ' -f1-3 /proc/loadavg) ==="

# Run 11 picked these on this box; no Part A, the window goes to the ABBA.
WC128="${WC128:-1,1}"
WC256="${WC256:-1,1}"
WFL="${WFL:-1}"
echo "$(stamp) [Run 12] WC128=$WC128 WC256=$WC256 OR_WFL=$WFL"

V6_TOK="+tok_exact_clean,+tok_cond_bcast,+tok_qkvg_packed,+tok_attn_mask_fused,+tok_rms_adaln_packed,+tok_min_mm_f16,+tok_mm2d"
V6_LOFI="+pair_block_lofi,+trimul_t2pk,+trimul_t2_psig,+trimul_ln_fused,+trimul_t1b8_near,+trimul_t1_lofi"
V6="${V6_LOFI},${V6_TOK}"

PART="${PART:-p150a-dev}"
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

SHIP=(TT_BIO_LEVERS="$V6" TT_BIO_BRES_WC="$WC128" TT_BIO_OR_WFL="$WFL")
KA=("${SHIP[@]}" TT_BIO_TOK_MIN_MM_BH=1 TT_BIO_TOK_MIN_MM_BH_KEEPACC=1)

run_fair "128_b32_base" 200 \
  -- "${FAIR128[@]}" --batch 32 --lane-width 32 --out "$OUT/fair_128_b32_base"

run_fair "128_b128_l64_v6_wc" 460 "${SHIP[@]}" \
  -- "${FAIR128[@]}" --batch 128 --lane-width 64 --heads-on-card --out "$OUT/fair_128_b128_l64_v6_wc"

for leg in b1 b2; do
  run_fair "128_b128_l64_keepacc_$leg" 460 "${KA[@]}" \
    -- "${FAIR128[@]}" --batch 128 --lane-width 64 --heads-on-card --out "$OUT/fair_128_b128_l64_keepacc_$leg"
done

run_fair "128_b128_l64_v6_wc_a2" 460 "${SHIP[@]}" \
  -- "${FAIR128[@]}" --batch 128 --lane-width 64 --heads-on-card --out "$OUT/fair_128_b128_l64_v6_wc_a2"

run_fair "256_b32_l16_v6_wc" 440 TT_BIO_LEVERS="$V6" TT_BIO_BRES_WC="$WC256" TT_BIO_OR_WFL="$WFL" \
  -- "${FAIR256[@]}" --batch 32 --lane-width 16 --heads-on-card --out "$OUT/fair_256_b32_l16_v6_wc"

run_fair "128_b192_l64_keepacc" 640 "${KA[@]}" \
  -- "${FAIR128[@]}" --batch 192 --lane-width 64 --heads-on-card --out "$OUT/fair_128_b192_l64_keepacc"

echo "$(stamp) === Run 12 ALLDONE ==="
