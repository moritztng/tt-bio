#!/usr/bin/env bash
# Grade 3: the arm that would actually ship at 128 if Run 11's timing clears, graded on its own.
#
# Grade 2 graded V6 + the BH minimal_matmul block set TOGETHER against Blackhole's default lever
# set (NORMAL_LEVERS; the V6 extras are Wormhole-only defaults), and failed on radius of gyration.
# That grade cannot say which half moved: V6 is PASS at 256 (Grade 1) but was never graded at 128.
# This runs the bit-exact-additions arm alone -- V6 + bmm_res whole-channel + outer_residual
# WRITE_FLUSH, no BH block table -- over the same four seeds, so it compares design-for-design
# against Grade 2's stored base legs.
#
# Leg `xcheck-1000` re-runs the BASE arm at seed 1000 on this card. Its digests must equal
# Grade 2's base-1000 digests; that is what licenses grading this arm (run on this card) against
# base legs run on another card, and it costs one leg.
#
# Usage: grade3_qb2.sh <card> [outdir]
set -euo pipefail
CARD="${1:-3}"
OUT="${2:-/home/ttuser/scratch/rfn-bh-small/grade3}"
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
PY="${PY:-/home/ttuser/tt-bio-dev/env/bin/python}"
W="${W:-/home/ttuser/rfd4-bundle}"
SPEC128="${SPEC128:-/home/ttuser/rfn-census/inputs/pdl1-128.yaml}"
PART="${PART:-p300c-grade}"
WC="${WC:-4,2}"
WFL="${WFL:-0}"

mkdir -p "$OUT"
export PATH="$HOME/.local/bin:/home/ttuser/.tenstorrent-venv/bin:/home/ttuser/tt-bio-dev/env/bin:$PATH"
export TT_VISIBLE_DEVICES="$CARD"
export TT_BIO_LEASE_CARDS="$CARD"
export TT_BIO_LEASE_HOLDER="worker:rfn-bh-small-grade3"
export PYTHONPATH="$ROOT"
export TT_METAL_WATCHER_DISABLE=1
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export MKL_NUM_THREADS=4
export TT_BIO_LEASE_TIMEOUT="${TT_BIO_LEASE_TIMEOUT:-1500}"

stamp() { date -u +"%Y-%m-%dT%H:%M:%SZ"; }
echo "$(stamp) === Grade 3 start host=$(hostname) card=$CARD part=$PART wc=$WC wfl=$WFL ==="

V6_TOK="+tok_exact_clean,+tok_cond_bcast,+tok_qkvg_packed,+tok_attn_mask_fused,+tok_rms_adaln_packed,+tok_min_mm_f16,+tok_mm2d"
V6="+pair_block_lofi,+trimul_t2pk,+trimul_t2_psig,+trimul_ln_fused,+trimul_t1b8_near,+trimul_t1_lofi,${V6_TOK}"
BITEXACT_ENV=(TT_BIO_LEVERS="$V6" TT_BIO_BRES_WC="$WC" TT_BIO_OR_WFL="$WFL")

run_leg() {
  local name="$1" seed="$2" hoc_flag="$3"; shift 3
  local -a envs=()
  while [ "$#" -gt 0 ] && [ "$1" != "--" ]; do envs+=("$1"); shift; done
  [ "$#" -gt 0 ] && shift
  local dir="$OUT/$name"
  [ -f "$dir/done" ] && { echo "$(stamp) [skip] $name already done"; return 0; }
  echo "$(stamp) [grade] $name seed=$seed"
  local -a hoc=()
  [ "$hoc_flag" = "hoc" ] && hoc=(--heads-on-card)
  local attempt
  for attempt in 1 2 3; do
    rm -rf "$dir"
    if timeout -s INT -k 60 2100 env "${envs[@]}" "$PY" "$ROOT/perf/rfd4/fair/run.py" \
      --spec "$SPEC128" --weights "$W" --part "$PART" --shared-box --max-foreign-cores 64 --quiet-timeout 0 \
      --batch 16 --lane-width 16 --batches 1 --max-attempts 2 --seed "$seed" "${hoc[@]}" --out "$dir"; then
      touch "$dir/done"
      return 0
    fi
    echo "$(stamp) [grade] $name attempt $attempt failed, retrying"
    sleep 60
  done
  echo "$(stamp) [grade] $name GAVE UP after 3 attempts"
  return 1
}

# The cross-card check first: if it does not reproduce Grade 2's base digests, nothing below is
# comparable to the stored base arm and the run says so instead of producing a grade.
run_leg "xcheck-1000" 1000 "" --
for s in 1000 1010 1100 1110; do
  run_leg "bx-$s" "$s" hoc "${BITEXACT_ENV[@]}" --
done

echo "$(stamp) === Grade 3 ALLDONE ==="
