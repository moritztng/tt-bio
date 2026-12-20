#!/usr/bin/env bash
set -euo pipefail
CARD="${1:-3}"
OUT="${2:-/home/ttuser/scratch/rfn-bh-small/out5}"
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
PY="/home/ttuser/rfd4-fair/env/bin/python"
W="/home/ttuser/rfd4-fair/bundle"
SPEC128="/home/ttuser/rfd4-fair/inputs/pdl1-128.yaml"
SPEC256="/home/ttuser/rfd4-fair/inputs/pdl1-256.yaml"

mkdir -p "$OUT"
export PATH="$HOME/.local/bin:/home/ttuser/.tenstorrent-venv/bin:/home/ttuser/rfd4-fair/env/bin:$PATH"
export TT_VISIBLE_DEVICES="$CARD"
export PYTHONPATH="$ROOT"
export TT_BIO_LEASE_HOLDER="rfn-bh-small"
export TT_METAL_WATCHER_DISABLE=1
export OMP_NUM_THREADS=1

stamp() { date -u +"%Y-%m-%dT%H:%M:%SZ"; }

echo "$(stamp) === Run 5 start card=$CARD sha=$(git -C "$ROOT" rev-parse --short HEAD 2>/dev/null || echo merged) load=$(cut -d' ' -f1-3 /proc/loadavg) ==="

# 1. Targeted probe: b32/b8 with t1b8_near+trimul_t1_lofi, B200-matched b128/b32, and per-op breakdown (~8-10 min)
timeout -s INT -k 60 1200 "$PY" "$ROOT/perf/rfd4/g2small/probe_run5.py" \
  --weights "$W" --cases 128:32,256:8,128:128,256:32 --breakdown 128:64,256:16 --reps 10 --out-dir "$OUT" \
  || echo "$(stamp) [1] probe_run5 WARN rc=$?"

# 2. Whole-design fair/run.py A/B (FIXED: env inside run_fair, not before bash function!)
FAIR128=(--spec "$SPEC128" --weights "$W" --part p150a-dev --batches 3 --shared-box --max-foreign-cores 64 --quiet-timeout 0)
FAIR256=(--spec "$SPEC256" --weights "$W" --part p150a-dev --batches 3 --shared-box --max-foreign-cores 64 --quiet-timeout 0)

run_fair() {
  local label="$1"; shift
  local -a envs=()
  while [ "$#" -gt 0 ] && [ "$1" != "--" ]; do
    envs+=("$1"); shift
  done
  [ "$#" -gt 0 ] && shift
  echo "$(stamp) [fair] $label"
  timeout -s INT -k 60 660 env "${envs[@]}" "$PY" "$ROOT/perf/rfd4/fair/run.py" "$@" \
    || echo "$(stamp) [fair] $label WARN rc=$?"
}

COMMON_ENV=(TT_BIO_T2_SBW=4 TT_BIO_T2_LN_FUSED=3 TT_BIO_T2_ZW=1 TT_BIO_T1_LN_FUSED=3 TT_BIO_T1_LN_BATCH=0 TT_BIO_T1_GATH_WR=1)
TOK_WIN="+tok_mm2d,+tok_rms_adaln"

# --- Priority 1: 128 b32 paired A/B (base, hifi2, plofi, full_lofi) ---
run_fair "128_b32_base" -- "${FAIR128[@]}" --batch 32 --lane-width 32 --out "$OUT/fair_128_b32_base"

run_fair "128_b32_hifi2" "${COMMON_ENV[@]}" \
  TT_BIO_LEVERS="+pair_block_fast,+trimul_t2pk,+trimul_t2_psig,+trimul_ln_fused,+trimul_t1b8_near,${TOK_WIN}" \
  -- "${FAIR128[@]}" --batch 32 --lane-width 32 --heads-on-card --out "$OUT/fair_128_b32_hifi2"

run_fair "128_b32_plofi" "${COMMON_ENV[@]}" \
  TT_BIO_LEVERS="+pair_block_lofi,+trimul_t2pk,+trimul_t2_psig,+trimul_ln_fused,+trimul_t1b8_near,${TOK_WIN}" \
  -- "${FAIR128[@]}" --batch 32 --lane-width 32 --heads-on-card --out "$OUT/fair_128_b32_plofi"

run_fair "128_b32_full_lofi" "${COMMON_ENV[@]}" TT_BIO_T2_LOFI=1 \
  TT_BIO_LEVERS="+pair_block_lofi,+trimul_t2pk,+trimul_t2_psig,+trimul_ln_fused,+trimul_t1b8_near,+trimul_t1_lofi,${TOK_WIN}" \
  -- "${FAIR128[@]}" --batch 32 --lane-width 32 --heads-on-card --out "$OUT/fair_128_b32_full_lofi"

# --- Priority 2: 256 b8 paired A/B (base, hifi2, plofi, full_lofi) ---
run_fair "256_b8_base" -- "${FAIR256[@]}" --batch 8 --lane-width 8 --out "$OUT/fair_256_b8_base"

run_fair "256_b8_hifi2" "${COMMON_ENV[@]}" \
  TT_BIO_LEVERS="+pair_block_fast,+trimul_t2pk,+trimul_t2_psig,+trimul_ln_fused,+trimul_t1b8_near,${TOK_WIN}" \
  -- "${FAIR256[@]}" --batch 8 --lane-width 8 --heads-on-card --out "$OUT/fair_256_b8_hifi2"

run_fair "256_b8_plofi" "${COMMON_ENV[@]}" \
  TT_BIO_LEVERS="+pair_block_lofi,+trimul_t2pk,+trimul_t2_psig,+trimul_ln_fused,+trimul_t1b8_near,${TOK_WIN}" \
  -- "${FAIR256[@]}" --batch 8 --lane-width 8 --heads-on-card --out "$OUT/fair_256_b8_plofi"

run_fair "256_b8_full_lofi" "${COMMON_ENV[@]}" TT_BIO_T2_LOFI=1 \
  TT_BIO_LEVERS="+pair_block_lofi,+trimul_t2pk,+trimul_t2_psig,+trimul_ln_fused,+trimul_t1b8_near,+trimul_t1_lofi,${TOK_WIN}" \
  -- "${FAIR256[@]}" --batch 8 --lane-width 8 --heads-on-card --out "$OUT/fair_256_b8_full_lofi"

# --- Priority 3: 128 b64 (hifi2, plofi, full_lofi) ---
run_fair "128_b64_hifi2" "${COMMON_ENV[@]}" \
  TT_BIO_LEVERS="+pair_block_fast,+trimul_t2pk,+trimul_t2_psig,+trimul_ln_fused,${TOK_WIN}" \
  -- "${FAIR128[@]}" --batch 64 --lane-width 64 --heads-on-card --out "$OUT/fair_128_b64_hifi2"

run_fair "128_b64_plofi" "${COMMON_ENV[@]}" \
  TT_BIO_LEVERS="+pair_block_lofi,+trimul_t2pk,+trimul_t2_psig,+trimul_ln_fused,${TOK_WIN}" \
  -- "${FAIR128[@]}" --batch 64 --lane-width 64 --heads-on-card --out "$OUT/fair_128_b64_plofi"

run_fair "128_b64_full_lofi" "${COMMON_ENV[@]}" TT_BIO_T2_LOFI=1 \
  TT_BIO_LEVERS="+pair_block_lofi,+trimul_t2pk,+trimul_t2_psig,+trimul_ln_fused,+trimul_t1_lofi,${TOK_WIN}" \
  -- "${FAIR128[@]}" --batch 64 --lane-width 64 --heads-on-card --out "$OUT/fair_128_b64_full_lofi"

# --- Priority 4: 256 b16 (hifi2, plofi, full_lofi) ---
run_fair "256_b16_hifi2" "${COMMON_ENV[@]}" \
  TT_BIO_LEVERS="+pair_block_fast,+trimul_t2pk,+trimul_t2_psig,+trimul_ln_fused,${TOK_WIN}" \
  -- "${FAIR256[@]}" --batch 16 --lane-width 16 --heads-on-card --out "$OUT/fair_256_b16_hifi2"

run_fair "256_b16_plofi" "${COMMON_ENV[@]}" \
  TT_BIO_LEVERS="+pair_block_lofi,+trimul_t2pk,+trimul_t2_psig,+trimul_ln_fused,${TOK_WIN}" \
  -- "${FAIR256[@]}" --batch 16 --lane-width 16 --heads-on-card --out "$OUT/fair_256_b16_plofi"

run_fair "256_b16_full_lofi" "${COMMON_ENV[@]}" TT_BIO_T2_LOFI=1 \
  TT_BIO_LEVERS="+pair_block_lofi,+trimul_t2pk,+trimul_t2_psig,+trimul_ln_fused,+trimul_t1_lofi,${TOK_WIN}" \
  -- "${FAIR256[@]}" --batch 16 --lane-width 16 --heads-on-card --out "$OUT/fair_256_b16_full_lofi"

# --- Priority 5: B200-matched wider batches (128 b128 & 256 b32) if probe passed ---
if grep -q '"name": "STACK_FULL_LOFI"' "$OUT/probe_128_b128.json" 2>/dev/null && ! grep -q '"error":' "$OUT/probe_128_b128.json"; then
  run_fair "128_b128_full_lofi" "${COMMON_ENV[@]}" TT_BIO_T2_LOFI=1 \
    TT_BIO_LEVERS="+pair_block_lofi,+trimul_t2pk,+trimul_t2_psig,+trimul_ln_fused,+trimul_t1_lofi,${TOK_WIN}" \
    -- "${FAIR128[@]}" --batch 128 --lane-width 128 --heads-on-card --out "$OUT/fair_128_b128_full_lofi"
fi

if grep -q '"name": "STACK_FULL_LOFI"' "$OUT/probe_256_b32.json" 2>/dev/null && ! grep -q '"error":' "$OUT/probe_256_b32.json"; then
  run_fair "256_b32_full_lofi" "${COMMON_ENV[@]}" TT_BIO_T2_LOFI=1 \
    TT_BIO_LEVERS="+pair_block_lofi,+trimul_t2pk,+trimul_t2_psig,+trimul_ln_fused,+trimul_t1_lofi,${TOK_WIN}" \
    -- "${FAIR256[@]}" --batch 32 --lane-width 32 --heads-on-card --out "$OUT/fair_256_b32_full_lofi"
fi

echo "$(stamp) === Run 5 ALLDONE ==="
