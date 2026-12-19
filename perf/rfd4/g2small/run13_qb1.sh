#!/usr/bin/env bash
# Run 13: keepacc at the width that has held the high-water mark, and a second ABBA pair.
#
# Run 12 measured keepacc at +1.90 % whole-design at 128 b128 l64 (A 1.07683 / 1.09034, B 1.09718 /
# 1.11117, each pair bit-identical to its twin), which clears D-rfn-249's 0.5 % line and puts the
# cell at 2.893x median / 2.911x best batch against the 3.00x line's 1.14501 dps. Its window cut
# the b192 l64 keepacc arm, and b192 l64 has been the high-water arm on Runs 8, 10 and 11.
#
# Arms, decisive first:
#   - 128 b32 base (anchor, fixes the G2 denominator in-window)
#   - 128 b192 l64 keepacc        (A) \
#   - 128 b192 l64 ship           (B)  | the ABBA this run exists for, at the widest arm
#   - 128 b192 l64 ship           (B)  |
#   - 128 b192 l64 keepacc        (A) /
#   - 128 b128 l64 keepacc        (the second pair of Run 12's cell, for the mean of two runs)
#
# Added after reading the lever table: `trunk_trace` ALREADY EXISTS (tt_bio/tenstorrent.py), replays
# the trunk from a capture instead of dispatching its 2,301 ops, and is bit-exact (a replay is the
# captured program on new input-buffer contents). It was measured as worth nothing at PopVax's
# 620-token Wormhole cell -- and the entry says why, in one sentence: the card was busy 82.2 s of
# 87.2, so dispatch ran inside the card's busy window. 128 tokens on Blackhole is the opposite
# regime (CENSUS: triangle kernels at 0.16 of roof; Run 8: 1.76 s of in-loop gaps at b64), and the
# entry itself says to keep the lever for exactly that case. So the trace ABBA goes FIRST, ahead of
# the b192 width arms: it is the only remaining lever that is bit-exact, so it needs no grade.
#
# Note on clocks: Run 12's legs sat at busy AICLK medians 1318-1331 MHz where Run 10 held 1343-1350
# on the same card, and the cell scales with the clock, so the arm order puts the widest arm first.
set -euo pipefail
CARD="${1:-3}"
OUT="${2:-/home/ttuser/scratch/rfn-bh-small/out13}"
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
PY="${PY:-/home/ttuser/tt-bio-dev/env/bin/python}"
W="${W:-/home/ttuser/rfd4-bundle}"
SPEC128="${SPEC128:-/home/ttuser/rfn-census/inputs/pdl1-128.yaml}"
SPEC256="${SPEC256:-/home/ttuser/rfn-census/inputs/pdl1-256.yaml}"

mkdir -p "$OUT"
export PATH="$HOME/.local/bin:/home/ttuser/.tenstorrent-venv/bin:/home/ttuser/tt-bio-dev/env/bin:$PATH"
export TT_VISIBLE_DEVICES="$CARD"
export TT_BIO_LEASE_CARDS="$CARD"
export TT_BIO_LEASE_HOLDER="worker:rfn-bh-small-r13"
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
echo "$(stamp) === Run 13 start host=$(hostname) card=$CARD load=$(cut -d' ' -f1-3 /proc/loadavg) ==="

# Run 11 picked these on this box; no Part A, the window goes to the ABBA.
WC128="${WC128:-1,1}"
WC256="${WC256:-1,1}"
WFL="${WFL:-1}"
echo "$(stamp) [Run 13] WC128=$WC128 WC256=$WC256 OR_WFL=$WFL"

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

KA_TR=("${KA[@]}")
KA_TR[0]="TT_BIO_LEVERS=${V6},+trunk_trace"

run_fair "128_b32_base" 200 \
  -- "${FAIR128[@]}" --batch 32 --lane-width 32 --out "$OUT/fair_128_b32_base"

# ABBA 1: trunk_trace on top of keepacc, at Run 12's cell so it is directly comparable.
run_fair "128_b128_l64_keepacc_a1" 460 "${KA[@]}" \
  -- "${FAIR128[@]}" --batch 128 --lane-width 64 --heads-on-card --out "$OUT/fair_128_b128_l64_keepacc_a1"

for leg in b1 b2; do
  run_fair "128_b128_l64_katrace_$leg" 460 "${KA_TR[@]}" \
    -- "${FAIR128[@]}" --batch 128 --lane-width 64 --heads-on-card --out "$OUT/fair_128_b128_l64_katrace_$leg"
done

run_fair "128_b128_l64_keepacc_a2" 460 "${KA[@]}" \
  -- "${FAIR128[@]}" --batch 128 --lane-width 64 --heads-on-card --out "$OUT/fair_128_b128_l64_keepacc_a2"

# Then the width that has held the high-water mark, with and without the trace.
run_fair "128_b192_l64_katrace" 640 "${KA_TR[@]}" \
  -- "${FAIR128[@]}" --batch 192 --lane-width 64 --heads-on-card --out "$OUT/fair_128_b192_l64_katrace"

run_fair "128_b192_l64_keepacc" 640 "${KA[@]}" \
  -- "${FAIR128[@]}" --batch 192 --lane-width 64 --heads-on-card --out "$OUT/fair_128_b192_l64_keepacc"

echo "$(stamp) === Run 13 ALLDONE ==="
