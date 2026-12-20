#!/usr/bin/env bash
# Grade 4: the keepacc lever at 128, graded against the shippable arm Grade 3 passed.
#
# Run 12's ABBA gave keepacc +1.90 % whole-design at 128 b128 l64 (two B legs bit-identical to each
# other, two A legs bit-identical to each other, A and B differ), which clears D-rfn-249's 0.5 %
# line and sends it to an n=64 grade. The reference is NOT Blackhole's default lever set but the
# arm that ships today: V6 + bmm_res whole-channel + outer_residual WRITE_FLUSH, i.e. Grade 3's
# `bx-*` legs, run on this same card at these same four seeds.
#
# Leg `xcheck-bx-1000` re-runs that shippable arm at seed 1000 on today's tree. Its digests must
# equal Grade 3's bx-1000 digests; that is what licenses grading against Grade 3's stored legs and
# it also proves the _dest_subblock clamp (577076f8df) left the default path untouched.
#
# Usage: grade4_qb2.sh <card> [outdir]
set -euo pipefail
CARD="${1:-2}"
OUT="${2:-/home/ttuser/scratch/rfn-bh-small/grade4}"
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
export TT_BIO_LEASE_HOLDER="worker:rfn-bh-small-grade4"
export PYTHONPATH="$ROOT"
export TT_METAL_WATCHER_DISABLE=1
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export MKL_NUM_THREADS=4
export TT_BIO_LEASE_TIMEOUT="${TT_BIO_LEASE_TIMEOUT:-1500}"

stamp() { date -u +"%Y-%m-%dT%H:%M:%SZ"; }
echo "$(stamp) === Grade 4 start host=$(hostname) card=$CARD part=$PART wc=$WC wfl=$WFL root=$ROOT ==="

V6_TOK="+tok_exact_clean,+tok_cond_bcast,+tok_qkvg_packed,+tok_attn_mask_fused,+tok_rms_adaln_packed,+tok_min_mm_f16,+tok_mm2d"
V6="+pair_block_lofi,+trimul_t2pk,+trimul_t2_psig,+trimul_ln_fused,+trimul_t1b8_near,+trimul_t1_lofi,${V6_TOK}"
SHIP=(TT_BIO_LEVERS="$V6" TT_BIO_BRES_WC="$WC" TT_BIO_OR_WFL="$WFL")
KA=("${SHIP[@]}" TT_BIO_TOK_MIN_MM_BH=1 TT_BIO_TOK_MIN_MM_BH_KEEPACC=1)

run_leg() {
  local name="$1" seed="$2"; shift 2
  local -a envs=()
  while [ "$#" -gt 0 ] && [ "$1" != "--" ]; do envs+=("$1"); shift; done
  [ "$#" -gt 0 ] && shift
  local dir="$OUT/$name"
  [ -f "$dir/done" ] && { echo "$(stamp) [skip] $name already done"; return 0; }
  echo "$(stamp) [grade] $name seed=$seed"
  local attempt
  for attempt in 1 2 3; do
    rm -rf "$dir"
    if timeout -s INT -k 60 2100 env "${envs[@]}" "$PY" "$ROOT/perf/rfd4/fair/run.py" \
      --spec "$SPEC128" --weights "$W" --part "$PART" --shared-box --max-foreign-cores 64 --quiet-timeout 0 \
      --batch 16 --lane-width 16 --batches 1 --max-attempts 2 --seed "$seed" --heads-on-card --out "$dir"; then
      touch "$dir/done"
      return 0
    fi
    echo "$(stamp) [grade] $name attempt $attempt failed, retrying"
    sleep 60
  done
  echo "$(stamp) [grade] $name GAVE UP after 3 attempts"
  return 1
}

# Reference gate first: today's tree must still reproduce Grade 3's shippable digests.
run_leg "xcheck-bx-1000" 1000 "${SHIP[@]}" --
for s in 1000 1010 1100 1110; do
  run_leg "ka-$s" "$s" "${KA[@]}" --
done

echo "$(stamp) === Grade 4 ALLDONE ==="
