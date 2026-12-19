#!/usr/bin/env bash
# rfn-tokblock Run 1: tok_out_mm_gres on the Blackhole 128 b128 l64 cell, A/B/B/A in one window on one card
# (D-rfn-252). A = the landing stack (keepacc), B = A + tok_out_mm_gres (attention and transition output
# projections take their gated residual in the matmul epilogue, 84 programs a step fewer at depth 3).
# Kill: B under +2.0 % whole-design vs A. Clock is sampled during every fold by fair/run.py.
#
# Usage (on qb1, from the staged tree): run1_qb1.sh <card> [outdir]
set -euo pipefail
CARD="${1:-2}"
OUT="${2:-/home/ttuser/scratch/rfn-tokblock/run1}"
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
PY="${PY:-/home/ttuser/tt-bio-dev/env/bin/python}"
W="${W:-/home/ttuser/rfd4-bundle}"
SPEC128="${SPEC128:-/home/ttuser/rfn-census/inputs/pdl1-128.yaml}"
PART="${PART:-p150a-dev}"

mkdir -p "$OUT"
export PATH="$HOME/.local/bin:/home/ttuser/.tenstorrent-venv/bin:/home/ttuser/tt-bio-dev/env/bin:$PATH"
export TT_VISIBLE_DEVICES="$CARD"
export TT_BIO_LEASE_CARDS="$CARD"
export TT_BIO_LEASE_HOLDER="worker:rfn-tokblock-r1"
export PYTHONPATH="$ROOT"
export TT_METAL_WATCHER_DISABLE=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export TT_BIO_LEASE_TIMEOUT="${TT_BIO_LEASE_TIMEOUT:-1500}"

stamp() { date -u +"%Y-%m-%dT%H:%M:%SZ"; }
WINDOW_S="${WINDOW_S:-2700}"
DEADLINE="${DEADLINE:-$(( $(date +%s) + WINDOW_S - 90 ))}"
room() { [ $(( DEADLINE - $(date +%s) )) -ge "$1" ]; }
echo "$(stamp) === tokblock run1 start host=$(hostname) card=$CARD tree=$(cat "$ROOT/TREE_SHA" 2>/dev/null) ==="

V6_TOK="+tok_exact_clean,+tok_cond_bcast,+tok_qkvg_packed,+tok_attn_mask_fused,+tok_rms_adaln_packed,+tok_min_mm_f16,+tok_mm2d"
V6="+pair_block_lofi,+trimul_t2pk,+trimul_t2_psig,+trimul_ln_fused,+trimul_t1b8_near,+trimul_t1_lofi,${V6_TOK}"
FAIR128=(--spec "$SPEC128" --weights "$W" --part "$PART" --batches 3 --shared-box --max-foreign-cores 64 --quiet-timeout 0)

run_fair() {
  local label="$1" need_s="$2"; shift 2
  local -a envs=()
  while [ "$#" -gt 0 ] && [ "$1" != "--" ]; do envs+=("$1"); shift; done
  [ "$#" -gt 0 ] && shift
  if [ -f "$OUT/$label.done" ]; then echo "$(stamp) [skip done] $label"; return 0; fi
  if ! room "$need_s"; then echo "$(stamp) [skip window] $label, $(( DEADLINE - $(date +%s) ))s left"; return 0; fi
  echo "$(stamp) [fair] $label"
  timeout -s INT -k 60 1800 env "${envs[@]}" "$PY" "$ROOT/perf/rfd4/tokblock/fair_counted.py" "$@" \
    && touch "$OUT/$label.done" || echo "$(stamp) [fair] $label WARN rc=$?"
}

KA=(TT_BIO_LEVERS="$V6" TT_BIO_BRES_WC=1,1 TT_BIO_OR_WFL=1 TT_BIO_TOK_MIN_MM_BH=1 TT_BIO_TOK_MIN_MM_BH_KEEPACC=1)
GRES=("${KA[@]}")
GRES[0]="TT_BIO_LEVERS=${V6},+tok_out_mm_gres"

CELL=(--batch 128 --lane-width 64 --heads-on-card)
run_fair a1 460 "${KA[@]}"   -- "${FAIR128[@]}" "${CELL[@]}" --out "$OUT/fair_a1"
run_fair b1 460 "${GRES[@]}" -- "${FAIR128[@]}" "${CELL[@]}" --out "$OUT/fair_b1"
run_fair b2 460 "${GRES[@]}" -- "${FAIR128[@]}" "${CELL[@]}" --out "$OUT/fair_b2"
run_fair a2 460 "${KA[@]}"   -- "${FAIR128[@]}" "${CELL[@]}" --out "$OUT/fair_a2"
# Device parity of the next lever's kernel (tok_adaln_node_norm, tree2 = 808f6134a5), no timing.
T2="$(dirname "$ROOT")/tree2"
if [ -d "$T2" ] && [ ! -f "$OUT/probe_post_rms.done" ] && room 240; then
  echo "$(stamp) [probe] post_rms on $T2"
  timeout -s INT -k 30 600 env PYTHONPATH="$T2" "$PY" "$T2/perf/rfd4/tokblock/probe_post_rms.py" \
    > "$OUT/probe_post_rms.log" 2>&1 && touch "$OUT/probe_post_rms.done" || echo "$(stamp) [probe] WARN rc=$?"
  grep PROBE "$OUT/probe_post_rms.log" || tail -5 "$OUT/probe_post_rms.log"
fi
# The G2 denominator's anchor, in-window, if room is left.
run_fair base_b32 200 -- "${FAIR128[@]}" --batch 32 --lane-width 32 --out "$OUT/fair_base_b32"
echo "$(stamp) === tokblock run1 ALLDONE ==="
