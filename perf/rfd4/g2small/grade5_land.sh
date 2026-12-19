#!/usr/bin/env bash
# Grade 5 (rfn-bh-land): keepacc graded on the LANDING tree, both arms on one card.
#
# The landing tree is current main plus the Blackhole token-track block tables and the
# _dest_subblock clamp, with main's T1 gather / trimul tail taken whole (the branch's gather
# rewrite is left behind). Main moved under rfn-bh-small since Grade 4 was graded, so Grade 3's
# stored shippable legs are no longer a valid reference: both arms run here, on this tree, on one
# card, at the same four seeds.
#
# Legs (9): sh-1000 doubles as the digest cross-check against Grade 4's xcheck-bx-1000.
#   sh-<seed>  ship arm: V6 levers, Blackhole block tables OFF (Wormhole blocks)
#   ka-<seed>  keepacc arm: the same plus TT_BIO_TOK_MIN_MM_BH=1 TT_BIO_TOK_MIN_MM_BH_KEEPACC=1
#
# Usage: grade5_land.sh <card> [outdir]
set -euo pipefail
CARD="${1:-3}"
OUT="${2:-/home/ttuser/scratch/rfn-bh-land/grade5}"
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
export TT_BIO_LEASE_HOLDER="worker:rfn-bh-land-grade5"
export PYTHONPATH="$ROOT"
export TT_METAL_WATCHER_DISABLE=1
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export MKL_NUM_THREADS=4
export TT_BIO_LEASE_TIMEOUT="${TT_BIO_LEASE_TIMEOUT:-1500}"

stamp() { date -u +"%Y-%m-%dT%H:%M:%SZ"; }
echo "$(stamp) === Grade 5 start host=$(hostname) card=$CARD part=$PART wc=$WC wfl=$WFL root=$ROOT sha=$(git -C "$ROOT" rev-parse --short HEAD 2>/dev/null || echo rsynced) ==="

V6_TOK="+tok_exact_clean,+tok_cond_bcast,+tok_qkvg_packed,+tok_attn_mask_fused,+tok_rms_adaln_packed,+tok_min_mm_f16,+tok_mm2d"
V6="+pair_block_lofi,+trimul_t2pk,+trimul_t2_psig,+trimul_ln_fused,+trimul_t1b8_near,+trimul_t1_lofi,${V6_TOK}"
SHIP=(TT_BIO_LEVERS="$V6" TT_BIO_BRES_WC="$WC" TT_BIO_OR_WFL="$WFL" TT_BIO_TOK_MIN_MM_BH=0)
KA=(TT_BIO_LEVERS="$V6" TT_BIO_BRES_WC="$WC" TT_BIO_OR_WFL="$WFL" TT_BIO_TOK_MIN_MM_BH=1 TT_BIO_TOK_MIN_MM_BH_KEEPACC=1)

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

# Ship arm first, seed 1000 first: that leg is also the cross-check against Grade 4's xcheck digest.
for s in 1000 1010 1100 1110; do
  run_leg "sh-$s" "$s" "${SHIP[@]}" --
done
for s in 1000 1010 1100 1110; do
  run_leg "ka-$s" "$s" "${KA[@]}" --
done

echo "$(stamp) === Grade 5 ALLDONE ==="
