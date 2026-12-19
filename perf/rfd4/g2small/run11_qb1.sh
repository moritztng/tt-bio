#!/usr/bin/env bash
# Run 11: Combined probe + paired whole-design fair/run.py A/B on qb1 p150a:
# Part A (~5 min): bit-exactness verification + bmm_res whole_ch micro-sweep (128 b64, 256 b32)
#                  + abl attribution + outer_residual WRITE_FLUSH + depth=3 Trunk A/B
#                  (V6 -> +bmm_wc -> +OR_WFL -> +BH_minmm_HiFi2 -> +BH_minmm_LoFi -> V6_end).
# Part B (~35 min): paired whole-design fair/run.py A/B using the measured best bmm_wc from Part A:
# Arms run decisive-first, so a short window still answers "does 128 clear 3.00x":
#   - 128 b32 base (anchor, fixes the G2 denominator in-window)
#   - 128 b128 l64 V6 + bmm_wc + OR_WFL (100% bit-exact vs V6)
#   - 128 b192 l64 V6 + bmm_wc + OR_WFL (the shippable high-water arm)
#   - 128 b64 V6 (ref) / + bmm_wc + OR_WFL (per-lever attribution ladder)
#   - 128 b128 l64 keepacc ABBA (D-rfn-249): A = the arm above, B, B = + TT_BIO_TOK_MIN_MM_BH=1
#     TT_BIO_TOK_MIN_MM_BH_KEEPACC=1, A again. Win < 0.5 % kills the BH matmul block family.
#   - 256 b32 l16 V6 + bmm_wc + OR_WFL
#   The BH_minmm_HiFi2 arms are gone: Grade 2 failed that block set and keepacc decides the family.
set -euo pipefail
CARD="${1:-2}"
OUT="${2:-/home/ttuser/scratch/rfn-bh-small/out11}"
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
PY="${PY:-/home/ttuser/tt-bio-dev/env/bin/python}"
W="${W:-/home/ttuser/rfd4-bundle}"
SPEC128="${SPEC128:-/home/ttuser/rfn-census/inputs/pdl1-128.yaml}"
SPEC256="${SPEC256:-/home/ttuser/rfn-census/inputs/pdl1-256.yaml}"

mkdir -p "$OUT"
export PATH="$HOME/.local/bin:/home/ttuser/.tenstorrent-venv/bin:/home/ttuser/tt-bio-dev/env/bin:$PATH"
export TT_VISIBLE_DEVICES="$CARD"
export TT_BIO_LEASE_CARDS="$CARD"
export TT_BIO_LEASE_HOLDER="worker:rfn-bh-small-r11"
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
echo "$(stamp) === Run 11 start host=$(hostname) card=$CARD load=$(cut -d' ' -f1-3 /proc/loadavg) ==="

# Part A: bit-exactness + micro + depth=3 Trunk A/B
if [ ! -f "$OUT/probe_bmm_wc.json" ]; then
  echo "$(stamp) [Part A] probe_bmm_wc.py"
  timeout -s INT -k 60 780 "$PY" "$ROOT/perf/rfd4/g2small/probe_bmm_wc.py" \
    --weights "$W" --out "$OUT/probe_bmm_wc.json" || echo "$(stamp) [Part A] WARN rc=$?, Part B uses fallback configs"
fi

# Extract winning wc configs (fallback 4,2 and 2,2) and whether OR_WFL helped
read -r WC128 WC256 WFL < <("$PY" -c "
import json, os
p = '$OUT/probe_bmm_wc.json'
d = json.load(open(p)) if os.path.exists(p) else {}
w128 = d.get('best_wc_128', [4, 2])
w256 = d.get('best_wc_256', [2, 2])
orr = d.get('outer_residual_128_b64', {})
wfl = 1 if orr.get('wfl_1', 999) < orr.get('wfl_0', 0) else 0
print(f'{w128[0]},{w128[1]} {w256[0]},{w256[1]} {wfl}')
")
echo "$(stamp) [Part B] selected WC128=$WC128 WC256=$WC256 OR_WFL=$WFL"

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

run_fair "128_b32_base" 200 \
  -- "${FAIR128[@]}" --batch 32 --lane-width 32 --out "$OUT/fair_128_b32_base"

run_fair "128_b128_l64_v6_wc" 460 TT_BIO_LEVERS="$V6" TT_BIO_BRES_WC="$WC128" TT_BIO_OR_WFL="$WFL" \
  -- "${FAIR128[@]}" --batch 128 --lane-width 64 --heads-on-card --out "$OUT/fair_128_b128_l64_v6_wc"

KA=(TT_BIO_LEVERS="$V6" TT_BIO_BRES_WC="$WC128" TT_BIO_OR_WFL="$WFL" TT_BIO_TOK_MIN_MM_BH=1 TT_BIO_TOK_MIN_MM_BH_KEEPACC=1)
for leg in b1 b2; do
  run_fair "128_b128_l64_keepacc_$leg" 460 "${KA[@]}" \
    -- "${FAIR128[@]}" --batch 128 --lane-width 64 --heads-on-card --out "$OUT/fair_128_b128_l64_keepacc_$leg"
done
run_fair "128_b128_l64_v6_wc_a2" 460 TT_BIO_LEVERS="$V6" TT_BIO_BRES_WC="$WC128" TT_BIO_OR_WFL="$WFL" \
  -- "${FAIR128[@]}" --batch 128 --lane-width 64 --heads-on-card --out "$OUT/fair_128_b128_l64_v6_wc_a2"

run_fair "128_b192_l64_v6_wc" 640 TT_BIO_LEVERS="$V6" TT_BIO_BRES_WC="$WC128" TT_BIO_OR_WFL="$WFL" \
  -- "${FAIR128[@]}" --batch 192 --lane-width 64 --heads-on-card --out "$OUT/fair_128_b192_l64_v6_wc"

run_fair "256_b32_l16_v6_wc" 440 TT_BIO_LEVERS="$V6" TT_BIO_BRES_WC="$WC256" TT_BIO_OR_WFL="$WFL" \
  -- "${FAIR256[@]}" --batch 32 --lane-width 16 --heads-on-card --out "$OUT/fair_256_b32_l16_v6_wc"

run_fair "128_b64_v6" 260 TT_BIO_LEVERS="$V6" \
  -- "${FAIR128[@]}" --batch 64 --lane-width 64 --heads-on-card --out "$OUT/fair_128_b64_v6"

run_fair "128_b64_v6_wc" 260 TT_BIO_LEVERS="$V6" TT_BIO_BRES_WC="$WC128" TT_BIO_OR_WFL="$WFL" \
  -- "${FAIR128[@]}" --batch 64 --lane-width 64 --heads-on-card --out "$OUT/fair_128_b64_v6_wc"

echo "$(stamp) === Run 11 ALLDONE ==="
