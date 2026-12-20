#!/usr/bin/env bash
# Grade 2: counterbalanced n=64 RFD4 binder quality grade at 128 tokens (pdl1-128.yaml,
# b16 x 4 seeds = 64 designs an arm) of the V7 Blackhole stack against Dec 2 main defaults.
#
# V7 = V6 (graded PASS at 256 in Grade 1) + bmm_res whole-channel (bit-exact, 9/9 max_diff 0.0)
#      + outer_residual WRITE_FLUSH (bit-exact) + BH minimal_matmul HiFi2 blocks.
# The only numerics mover in the stack is the HiFi2 block set (Run 9 s_err 0.00383), so this
# grades the stack as a stack, which is the rule: perturbations are sub-additive and are never
# approved by summing single readings.
#
# Usage: grade_bh_v7.sh <card> [outdir]
#   WC=<cx,cy>  bmm_res whole-channel plan Run 11 measured best (default 4,2)
#   WFL=<0|1>   outer_residual WRITE_FLUSH as Run 11 measured it (default 0)
#   PART=p150a-dev (qb1) | p300c-grade (qb2)
set -euo pipefail
CARD="${1:-1}"
OUT="${2:-/home/ttuser/scratch/rfn-bh-small/grade2}"
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
PY="${PY:-/home/ttuser/tt-bio-dev/env/bin/python}"
W="${W:-/home/ttuser/rfd4-bundle}"
SPEC128="${SPEC128:-/home/ttuser/rfn-census/inputs/pdl1-128.yaml}"
PART="${PART:-p150a-dev}"
WC="${WC:-4,2}"
WFL="${WFL:-0}"

mkdir -p "$OUT"
export PATH="$HOME/.local/bin:/home/ttuser/.tenstorrent-venv/bin:/home/ttuser/tt-bio-dev/env/bin:$PATH"
export TT_VISIBLE_DEVICES="$CARD"
export TT_BIO_LEASE_CARDS="$CARD"
export TT_BIO_LEASE_HOLDER="worker:rfn-bh-small-grade2"
export PYTHONPATH="$ROOT"
export TT_METAL_WATCHER_DISABLE=1
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export MKL_NUM_THREADS=4
# The booking board is advisory and a fleet row can hold a chip it did not book: wait the holder
# out rather than die on DeviceInUseError after the default 120 s.
export TT_BIO_LEASE_TIMEOUT="${TT_BIO_LEASE_TIMEOUT:-1500}"

stamp() { date -u +"%Y-%m-%dT%H:%M:%SZ"; }
echo "$(stamp) === Grade 2 start host=$(hostname) card=$CARD part=$PART wc=$WC wfl=$WFL ==="

V6_TOK="+tok_exact_clean,+tok_cond_bcast,+tok_qkvg_packed,+tok_attn_mask_fused,+tok_rms_adaln_packed,+tok_min_mm_f16,+tok_mm2d"
V6="+pair_block_lofi,+trimul_t2pk,+trimul_t2_psig,+trimul_ln_fused,+trimul_t1b8_near,+trimul_t1_lofi,${V6_TOK}"
V7_ENV=(TT_BIO_LEVERS="$V6" TT_BIO_BRES_WC="$WC" TT_BIO_OR_WFL="$WFL" TT_BIO_TOK_MIN_MM_BH=1)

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

# ABBA over 4 seeds: v7 first on 1000/1110, base first on 1010/1100, so arm order and seed are
# counterbalanced and a drifting chip cannot favour one arm.
run_leg "v7-1000"   1000 hoc "${V7_ENV[@]}" --
run_leg "base-1000" 1000 ""  --
run_leg "base-1010" 1010 ""  --
run_leg "v7-1010"   1010 hoc "${V7_ENV[@]}" --
run_leg "base-1100" 1100 ""  --
run_leg "v7-1100"   1100 hoc "${V7_ENV[@]}" --
run_leg "v7-1110"   1110 hoc "${V7_ENV[@]}" --
run_leg "base-1110" 1110 ""  --

echo "$(stamp) === Grade 2 ALLDONE ==="
