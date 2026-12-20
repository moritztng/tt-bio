#!/usr/bin/env bash
# Counterbalanced n=32 RFD4 binder quality grade at 256 tokens (pdl1-256.yaml, b16 x 2 legs = 32 designs/arm)
# on a single booked Blackhole chip (qb2 card 1).
set -euo pipefail
CARD="${1:-1}"
OUT="${2:-/home/ttuser/scratch/rfn-bh-small/grade1}"
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
PY="${PY:-/home/ttuser/tt-bio-dev/env/bin/python}"
W="${W:-/home/ttuser/rfd4-bundle}"
SPEC256="${SPEC256:-/home/ttuser/rfn-census/inputs/pdl1-256.yaml}"

mkdir -p "$OUT"
export PATH="$HOME/.local/bin:/home/ttuser/.tenstorrent-venv/bin:/home/ttuser/tt-bio-dev/env/bin:$PATH"
export TT_VISIBLE_DEVICES="$CARD"
export TT_BIO_LEASE_CARDS="$CARD"
export TT_BIO_LEASE_HOLDER="worker:rfn-bh-small-grade1"
export PYTHONPATH="$ROOT"
export TT_METAL_WATCHER_DISABLE=1
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export MKL_NUM_THREADS=4
# Both earlier attempts died on DeviceInUseError after the default 120 s lease wait: the booking
# board is advisory and a fleet row can hold a chip it did not book. Wait the holder out instead.
export TT_BIO_LEASE_TIMEOUT="${TT_BIO_LEASE_TIMEOUT:-1500}"

stamp() { date -u +"%Y-%m-%dT%H:%M:%SZ"; }
echo "$(stamp) === Grade 1 start host=$(hostname) card=$CARD sha=$(git -C "$ROOT" rev-parse --short HEAD 2>/dev/null || echo synced) ==="

COMMON_ENV=(TT_BIO_T2_SBW=4 TT_BIO_T2_LN_FUSED=3 TT_BIO_T2_ZW=1 TT_BIO_T1_LN_FUSED=3 TT_BIO_T1_LN_BATCH=0 TT_BIO_T1_GATH_WR=1)
V6_TOK="+tok_exact_clean,+tok_cond_bcast,+tok_qkvg_packed,+tok_attn_mask_fused,+tok_rms_adaln_packed,+tok_min_mm_f16,+tok_mm2d"
V6_T1LOFI="+pair_block_lofi,+trimul_t2pk,+trimul_t2_psig,+trimul_ln_fused,+trimul_t1b8_near,+trimul_t1_lofi,${V6_TOK}"

run_leg() {
  local name="$1" seed="$2" extra_flag="$3"; shift 3
  local -a envs=()
  while [ "$#" -gt 0 ] && [ "$1" != "--" ]; do
    envs+=("$1"); shift
  done
  [ "$#" -gt 0 ] && shift
  local dir="$OUT/$name"
  if [ -f "$dir/done" ]; then
    echo "$(stamp) [skip] $name already done"
    return 0
  fi
  echo "$(stamp) [grade] $name seed=$seed"
  local -a hoc=()
  [ "$extra_flag" = "hoc" ] && hoc=(--heads-on-card)
  local attempt
  for attempt in 1 2 3; do
    rm -rf "$dir"
    if timeout -s INT -k 60 2100 env "${envs[@]}" "$PY" "$ROOT/perf/rfd4/fair/run.py" \
      --spec "$SPEC256" --weights "$W" --part p300c-grade --shared-box --max-foreign-cores 64 --quiet-timeout 0 \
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

# Counterbalanced ABBA: 16 designs/leg x 2 seeds (1000, 1100) = 32 designs per arm
# Part a (seed 1000): full_lofi -> t1lofi -> base
run_leg "full_lofi-a" 1000 hoc "${COMMON_ENV[@]}" TT_BIO_T2_LOFI=1 TT_BIO_LEVERS="$V6_T1LOFI" --
run_leg "t1lofi-a"    1000 hoc "${COMMON_ENV[@]}" TT_BIO_LEVERS="$V6_T1LOFI" --
run_leg "base-a"      1000 ""  --

# Part b (seed 1100): base -> t1lofi -> full_lofi
run_leg "base-b"      1100 ""  --
run_leg "t1lofi-b"    1100 hoc "${COMMON_ENV[@]}" TT_BIO_LEVERS="$V6_T1LOFI" --
run_leg "full_lofi-b" 1100 hoc "${COMMON_ENV[@]}" TT_BIO_T2_LOFI=1 TT_BIO_LEVERS="$V6_T1LOFI" --

echo "$(stamp) === Grade 1 ALLDONE ==="
