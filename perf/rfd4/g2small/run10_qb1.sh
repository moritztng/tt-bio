#!/usr/bin/env bash
# Run 10 (D-rfn-234): paired whole-design measurement of both bit-exact host wins on Blackhole
# (3.1x faster byte-identical CIF writer + chunked write_designs, and device_heads on interleaved
# lanes) at 128 b64, 128 b128 l64 (hoc vs hh A/B), 128 b192 l64 (hoc), and 256 b32 l16 (hoc),
# all with zero T1/T2 env knobs (relying on fbf6dbfc81 auto-defaults).
set -euo pipefail
CARD="${1:-3}"
OUT="${2:-/home/ttuser/scratch/rfn-bh-small/out10}"
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
PY="${PY:-/home/ttuser/tt-bio-dev/env/bin/python}"
W="${W:-/home/ttuser/rfd4-bundle}"
SPEC128="${SPEC128:-/home/ttuser/rfn-census/inputs/pdl1-128.yaml}"
SPEC256="${SPEC256:-/home/ttuser/rfn-census/inputs/pdl1-256.yaml}"

mkdir -p "$OUT"
export PATH="$HOME/.local/bin:/home/ttuser/.tenstorrent-venv/bin:/home/ttuser/tt-bio-dev/env/bin:$PATH"
export TT_VISIBLE_DEVICES="$CARD"
export TT_BIO_LEASE_CARDS="$CARD"
export TT_BIO_LEASE_HOLDER="worker:rfn-bh-small-r10"
export PYTHONPATH="$ROOT"
export TT_METAL_WATCHER_DISABLE=1
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export MKL_NUM_THREADS=4
export TT_BIO_LEASE_TIMEOUT="${TT_BIO_LEASE_TIMEOUT:-1500}"

stamp() { date -u +"%Y-%m-%dT%H:%M:%SZ"; }
WINDOW_S="${WINDOW_S:-3000}"
DEADLINE="${DEADLINE:-$(( $(date +%s) + WINDOW_S - 90 ))}"
room() { [ $(( DEADLINE - $(date +%s) )) -ge "$1" ]; }
echo "$(stamp) === Run 10 start host=$(hostname) card=$CARD load=$(cut -d' ' -f1-3 /proc/loadavg) ==="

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

run_fair "128_b32_base" 240 \
  -- "${FAIR128[@]}" --batch 32 --lane-width 32 --out "$OUT/fair_128_b32_base"

run_fair "128_b64_v6" 300 TT_BIO_LEVERS="$V6" \
  -- "${FAIR128[@]}" --batch 64 --lane-width 64 --heads-on-card --out "$OUT/fair_128_b64_v6"

run_fair "128_b128_l64_hoc" 540 TT_BIO_LEVERS="$V6" \
  -- "${FAIR128[@]}" --batch 128 --lane-width 64 --heads-on-card --out "$OUT/fair_128_b128_l64_hoc"

run_fair "128_b192_l64_hoc" 720 TT_BIO_LEVERS="$V6" \
  -- "${FAIR128[@]}" --batch 192 --lane-width 64 --heads-on-card --out "$OUT/fair_128_b192_l64_hoc"

run_fair "128_b128_l64_hh" 540 TT_BIO_LEVERS="$V6" \
  -- "${FAIR128[@]}" --batch 128 --lane-width 64 --out "$OUT/fair_128_b128_l64_hh"

run_fair "256_b32_l16_hoc" 480 TT_BIO_LEVERS="$V6" \
  -- "${FAIR256[@]}" --batch 32 --lane-width 16 --heads-on-card --out "$OUT/fair_256_b32_l16_hoc"

echo "$(stamp) === Run 10 ALLDONE ==="
