#!/usr/bin/env bash
# rfn-tokblock on qb2 (Blackhole p300c): one-cell A/B/B/A (run1: tok_out_mm_gres) or A/S/S/A
# (run2: tok_out_mm_gres + tok_adaln_node_norm, gated on probe_post_rms.py) at 128 b128 l64 (D-rfn-252).
# Clock is sampled during every fold by fair/run.py.
#
# Usage (on qb2/qb1, from the staged tree): run_qb2.sh <run1|run2|probe3|run3|run4|run5_ship|grade128|grade128_ship> <card> [outdir]
set -euo pipefail
MODE="${1:?usage: run_qb2.sh <run1|run2|probe3|run3|run4|run5_ship|grade128|grade128_ship> <card> [outdir]}"
CARD="${2:?usage: run_qb2.sh <run1|run2|probe3|run3|run4|run5_ship|grade128|grade128_ship> <card> [outdir]}"
OUT="${3:-/home/ttuser/scratch/rfn-tokblock/${MODE}_qb2_c${CARD}}"
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
PY="${PY:-/home/ttuser/tt-bio-dev/env/bin/python}"
W="${W:-/home/ttuser/rfd4-bundle}"
SPEC128="${SPEC128:-/home/ttuser/rfn-census/inputs/pdl1-128.yaml}"
PART="${PART:-p300c-dev}"

mkdir -p "$OUT"
export PATH="$HOME/.local/bin:/home/ttuser/.tenstorrent-venv/bin:/home/ttuser/tt-bio-dev/env/bin:$PATH"
export TT_VISIBLE_DEVICES="$CARD"
export TT_BIO_LEASE_CARDS="$CARD"
export TT_BIO_LEASE_HOLDER="worker:rfn-tokblock-${MODE}"
export PYTHONPATH="$ROOT"
export TT_METAL_WATCHER_DISABLE=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export TT_BIO_LEASE_TIMEOUT="${TT_BIO_LEASE_TIMEOUT:-1500}"

stamp() { date -u +"%Y-%m-%dT%H:%M:%SZ"; }
WINDOW_S="${WINDOW_S:-3600}"
DEADLINE="${DEADLINE:-$(( $(date +%s) + WINDOW_S - 90 ))}"
room() { [ $(( DEADLINE - $(date +%s) )) -ge "$1" ]; }
echo "$(stamp) === tokblock $MODE start host=$(hostname) card=$CARD part=$PART tree=$(cat "$ROOT/TREE_SHA" 2>/dev/null) ==="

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
  local rc=0
  timeout -s INT -k 60 1800 env "${envs[@]}" "$PY" "$ROOT/perf/rfd4/tokblock/fair_counted.py" "$@" || rc=$?
  if [ "$rc" -ne 0 ]; then
    echo "$(stamp) [fair] $label FAILED rc=$rc" >&2
    return "$rc"
  fi
  touch "$OUT/$label.done"
}

KA=(TT_BIO_LEVERS="$V6" TT_BIO_BRES_WC=1,1 TT_BIO_OR_WFL=1 TT_BIO_TOK_MIN_MM_BH=1 TT_BIO_TOK_MIN_MM_BH_KEEPACC=1)
CELL=(--batch 128 --lane-width 64 --heads-on-card)

if [ "$MODE" = "run1" ]; then
  GRES=("${KA[@]}")
  GRES[0]="TT_BIO_LEVERS=${V6},+tok_out_mm_gres"
  run_fair a1 500 "${KA[@]}"   -- "${FAIR128[@]}" "${CELL[@]}" --out "$OUT/fair_a1"
  run_fair b1 500 "${GRES[@]}" -- "${FAIR128[@]}" "${CELL[@]}" --out "$OUT/fair_b1"
  run_fair b2 500 "${GRES[@]}" -- "${FAIR128[@]}" "${CELL[@]}" --out "$OUT/fair_b2"
  run_fair a2 500 "${KA[@]}"   -- "${FAIR128[@]}" "${CELL[@]}" --out "$OUT/fair_a2"
  run_fair base_b32 240 -- "${FAIR128[@]}" --batch 32 --lane-width 32 --out "$OUT/fair_base_b32"
elif [ "$MODE" = "run2" ]; then
  if [ ! -f "$OUT/probe_post_rms.done" ]; then
    echo "$(stamp) [probe] post_rms on $ROOT"
    if ! timeout -s INT -k 30 600 "$PY" "$ROOT/perf/rfd4/tokblock/probe_post_rms.py" > "$OUT/probe_post_rms.log" 2>&1; then
      echo "$(stamp) [abort] post_rms probe FAILED"
      cat "$OUT/probe_post_rms.log"
      exit 3
    fi
    grep PROBE "$OUT/probe_post_rms.log" || tail -10 "$OUT/probe_post_rms.log"
    touch "$OUT/probe_post_rms.done"
  fi
  STACK=("${KA[@]}")
  STACK[0]="TT_BIO_LEVERS=${V6},+tok_out_mm_gres,+tok_adaln_node_norm"
  run_fair a1 500 "${KA[@]}"    -- "${FAIR128[@]}" "${CELL[@]}" --out "$OUT/fair_a1"
  run_fair s1 500 "${STACK[@]}" -- "${FAIR128[@]}" "${CELL[@]}" --out "$OUT/fair_s1"
  run_fair s2 500 "${STACK[@]}" -- "${FAIR128[@]}" "${CELL[@]}" --out "$OUT/fair_s2"
  run_fair a2 500 "${KA[@]}"    -- "${FAIR128[@]}" "${CELL[@]}" --out "$OUT/fair_a2"
  run_fair base_b32 240 -- "${FAIR128[@]}" --batch 32 --lane-width 32 --out "$OUT/fair_base_b32"
elif [ "$MODE" = "probe3" ]; then
  echo "$(stamp) [probe] mm_gate on $ROOT"
  if ! timeout -s INT -k 30 600 "$PY" "$ROOT/perf/rfd4/tokblock/probe_mm_gate.py" > "$OUT/probe_mm_gate.log" 2>&1; then
    echo "$(stamp) [abort] mm_gate probe FAILED"
    cat "$OUT/probe_mm_gate.log"
    exit 3
  fi
  cat "$OUT/probe_mm_gate.log"
  touch "$OUT/probe_mm_gate.done"
elif [ "$MODE" = "run3" ]; then
  if [ ! -f "$OUT/probe_mm_gate.done" ]; then
    echo "$(stamp) [probe] mm_gate on $ROOT"
    if ! timeout -s INT -k 30 600 "$PY" "$ROOT/perf/rfd4/tokblock/probe_mm_gate.py" > "$OUT/probe_mm_gate.log" 2>&1; then
      echo "$(stamp) [abort] mm_gate probe FAILED"
      cat "$OUT/probe_mm_gate.log"
      exit 3
    fi
    cat "$OUT/probe_mm_gate.log"
    touch "$OUT/probe_mm_gate.done"
  fi
  STACK3=("${KA[@]}")
  STACK3[0]="TT_BIO_LEVERS=${V6},+tok_out_mm_gres,+tok_adaln_node_norm,+tok_fc_mm_gate"
  run_fair a1 500 "${KA[@]}"     -- "${FAIR128[@]}" "${CELL[@]}" --out "$OUT/fair_a1"
  run_fair s1 500 "${STACK3[@]}" -- "${FAIR128[@]}" "${CELL[@]}" --out "$OUT/fair_s1"
  run_fair s2 500 "${STACK3[@]}" -- "${FAIR128[@]}" "${CELL[@]}" --out "$OUT/fair_s2"
  run_fair a2 500 "${KA[@]}"     -- "${FAIR128[@]}" "${CELL[@]}" --out "$OUT/fair_a2"
  run_fair base_b32 240 -- "${FAIR128[@]}" --batch 32 --lane-width 32 --out "$OUT/fair_base_b32"
elif [ "$MODE" = "run4" ]; then
  if [ ! -f "$OUT/probe_mm_gate.done" ]; then
    echo "$(stamp) [probe] mm_gate on $ROOT"
    if ! timeout -s INT -k 30 600 "$PY" "$ROOT/perf/rfd4/tokblock/probe_mm_gate.py" > "$OUT/probe_mm_gate.log" 2>&1; then
      echo "$(stamp) [abort] mm_gate probe FAILED"
      cat "$OUT/probe_mm_gate.log"
      exit 3
    fi
    cat "$OUT/probe_mm_gate.log"
    touch "$OUT/probe_mm_gate.done"
  fi
  STACK3=("${KA[@]}")
  STACK3[0]="TT_BIO_LEVERS=${V6},+tok_out_mm_gres,+tok_adaln_node_norm,+tok_fc_mm_gate"
  run_fair a1 500 "${KA[@]}"     -- "${FAIR128[@]}" "${CELL[@]}" --out "$OUT/fair_a1"
  run_fair s1 500 "${STACK3[@]}" -- "${FAIR128[@]}" "${CELL[@]}" --out "$OUT/fair_s1"
  run_fair s2 500 "${STACK3[@]}" -- "${FAIR128[@]}" "${CELL[@]}" --out "$OUT/fair_s2"
  run_fair a2 500 "${KA[@]}"     -- "${FAIR128[@]}" "${CELL[@]}" --out "$OUT/fair_a2"
  run_fair base_b32 240 -- "${FAIR128[@]}" --batch 32 --lane-width 32 --out "$OUT/fair_base_b32"
elif [ "$MODE" = "run5_ship" ]; then
  # D-rfn-263: ABBA of S3 vs ship (TT_BIO_TOK_MIN_MM_BH=0, TT_BIO_TOK_MIN_MM_BH_KEEPACC=0) at 128 b128 l64.
  SH=(TT_BIO_LEVERS="$V6" TT_BIO_BRES_WC=1,1 TT_BIO_OR_WFL=1 TT_BIO_TOK_MIN_MM_BH=0 TT_BIO_TOK_MIN_MM_BH_KEEPACC=0)
  STACK3=("${SH[@]}")
  STACK3[0]="TT_BIO_LEVERS=${V6},+tok_out_mm_gres,+tok_adaln_node_norm,+tok_fc_mm_gate"
  run_fair a1 500 "${SH[@]}"     -- "${FAIR128[@]}" "${CELL[@]}" --out "$OUT/fair_a1"
  run_fair s1 500 "${STACK3[@]}" -- "${FAIR128[@]}" "${CELL[@]}" --out "$OUT/fair_s1"
  run_fair s2 500 "${STACK3[@]}" -- "${FAIR128[@]}" "${CELL[@]}" --out "$OUT/fair_s2"
  run_fair a2 500 "${SH[@]}"     -- "${FAIR128[@]}" "${CELL[@]}" --out "$OUT/fair_a2"
  run_fair base_b32 240 -- "${FAIR128[@]}" --batch 32 --lane-width 32 --out "$OUT/fair_base_b32"
elif [ "$MODE" = "grade128" ]; then
  # Official n=64 grade legs on one card: keepacc (a-*) vs S3 (s3-*), 128 b16, seeds 1000/1010/1100/1110.
  STACK3=("${KA[@]}")
  STACK3[0]="TT_BIO_LEVERS=${V6},+tok_out_mm_gres,+tok_adaln_node_norm,+tok_fc_mm_gate"
  GF=(--spec "$SPEC128" --weights "$W" --part "$PART" --shared-box --max-foreign-cores 64 --quiet-timeout 0
      --batch 16 --lane-width 16 --batches 1 --max-attempts 2 --heads-on-card)
  for s in 1000 1010 1100 1110; do
    run_fair "a-$s"  300 "${KA[@]}"     -- "${GF[@]}" --seed "$s" --out "$OUT/a-$s"
    run_fair "s3-$s" 300 "${STACK3[@]}" -- "${GF[@]}" --seed "$s" --out "$OUT/s3-$s"
  done
elif [ "$MODE" = "grade128_ship" ]; then
  # Official n=64 grade legs on one card: ship (a-*) vs S3+ship (s3-*), 128 b16, seeds 1000/1010/1100/1110.
  SH=(TT_BIO_LEVERS="$V6" TT_BIO_BRES_WC=1,1 TT_BIO_OR_WFL=1 TT_BIO_TOK_MIN_MM_BH=0 TT_BIO_TOK_MIN_MM_BH_KEEPACC=0)
  STACK3=("${SH[@]}")
  STACK3[0]="TT_BIO_LEVERS=${V6},+tok_out_mm_gres,+tok_adaln_node_norm,+tok_fc_mm_gate"
  GF=(--spec "$SPEC128" --weights "$W" --part "$PART" --shared-box --max-foreign-cores 64 --quiet-timeout 0
      --batch 16 --lane-width 16 --batches 1 --max-attempts 2 --heads-on-card)
  for s in 1000 1010 1100 1110; do
    run_fair "a-$s"  300 "${SH[@]}"     -- "${GF[@]}" --seed "$s" --out "$OUT/a-$s"
    run_fair "s3-$s" 300 "${STACK3[@]}" -- "${GF[@]}" --seed "$s" --out "$OUT/s3-$s"
  done
else
  echo "unknown mode: $MODE" >&2
  exit 2
fi
echo "$(stamp) === tokblock $MODE ALLDONE ==="
