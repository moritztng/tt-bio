#!/usr/bin/env bash
set -euo pipefail
CARD="${1:-3}"
OUT="${2:-/home/ttuser/scratch/rfn-bh-small/out3}"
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

echo "$(stamp) === Run 3 start card=$CARD sha=$(git -C "$ROOT" rev-parse --short HEAD 2>/dev/null || echo merged) tt-smi=$(command -v tt-smi || echo missing) load=$(cut -d' ' -f1-3 /proc/loadavg) ==="

# 1. Single-process traced lever & full-stack screen across all 4 cells (~15-18 min)
timeout -s INT -k 60 1800 "$PY" "$ROOT/perf/rfd4/g2small/probe_run3.py" \
  --weights "$W" --cases 128:32,256:8,128:64,256:16 --reps 16 --out-dir "$OUT" --t1-abl-last \
  || echo "$(stamp) [1] probe_run3 WARN rc=$?"

# 2. Whole-design fair/run.py A/B on the unified stacks (+heads-on-card)
FAIR128=(--spec "$SPEC128" --weights "$W" --part p150a-dev --batches 3 --shared-box --max-foreign-cores 64 --quiet-timeout 0)
FAIR256=(--spec "$SPEC256" --weights "$W" --part p150a-dev --batches 3 --shared-box --max-foreign-cores 64 --quiet-timeout 0)

run_fair() {
  local label="$1"; shift
  echo "$(stamp) [fair] $label"
  timeout -s INT -k 60 600 "$PY" "$ROOT/perf/rfd4/fair/run.py" "$@" \
    || echo "$(stamp) [fair] $label WARN rc=$?"
}

# 128 b32: base vs STACK_HIFI2+hoc vs STACK_PAIR_LOFI+hoc vs STACK_PAIR_T2LOFI+hoc
run_fair "128_b32_base" "${FAIR128[@]}" --batch 32 --lane-width 32 --out "$OUT/fair_128_b32_base"

TT_BIO_LEVERS="+pair_block_fast,+trimul_t2pk,+trimul_t2_psig,+trimul_ln_fused" \
TT_BIO_T2_SBW=4 TT_BIO_T2_LN_FUSED=3 TT_BIO_T1_LN_FUSED=3 TT_BIO_T1_LN_BATCH=2 TT_BIO_T1_GATH_WR=1 \
  run_fair "128_b32_hifi2" "${FAIR128[@]}" --batch 32 --lane-width 32 --heads-on-card --out "$OUT/fair_128_b32_hifi2"

TT_BIO_LEVERS="+pair_block_lofi,+trimul_t2pk,+trimul_t2_psig,+trimul_ln_fused" \
TT_BIO_T2_SBW=4 TT_BIO_T2_LN_FUSED=3 TT_BIO_T1_LN_FUSED=3 TT_BIO_T1_LN_BATCH=2 TT_BIO_T1_GATH_WR=1 \
  run_fair "128_b32_plofi" "${FAIR128[@]}" --batch 32 --lane-width 32 --heads-on-card --out "$OUT/fair_128_b32_plofi"

TT_BIO_LEVERS="+pair_block_lofi,+trimul_t2pk,+trimul_t2_psig,+trimul_ln_fused" \
TT_BIO_T2_SBW=4 TT_BIO_T2_LN_FUSED=3 TT_BIO_T2_LOFI=1 TT_BIO_T1_LN_FUSED=3 TT_BIO_T1_LN_BATCH=2 TT_BIO_T1_GATH_WR=1 \
  run_fair "128_b32_plofi_t2lofi" "${FAIR128[@]}" --batch 32 --lane-width 32 --heads-on-card --out "$OUT/fair_128_b32_plofi_t2lofi"

# 128 b64 without trimul_t1b8 (fixes T1 +17% blowup so bmm_res -35% shows through!)
TT_BIO_LEVERS="+pair_block_lofi,+trimul_t2pk,+trimul_t2_psig,+trimul_ln_fused,-trimul_t1b8" \
TT_BIO_T2_SBW=4 TT_BIO_T2_LN_FUSED=3 TT_BIO_T1_LN_FUSED=3 TT_BIO_T1_LN_BATCH=2 TT_BIO_T1_GATH_WR=1 \
  run_fair "128_b64_plofi_nob8" "${FAIR128[@]}" --batch 64 --lane-width 64 --heads-on-card --out "$OUT/fair_128_b64_plofi_nob8"

TT_BIO_LEVERS="+pair_block_lofi,+trimul_t2pk,+trimul_t2_psig,+trimul_ln_fused,-trimul_t1b8" \
TT_BIO_T2_SBW=4 TT_BIO_T2_LN_FUSED=3 TT_BIO_T2_LOFI=1 TT_BIO_T1_LN_FUSED=3 TT_BIO_T1_LN_BATCH=2 TT_BIO_T1_GATH_WR=1 \
  run_fair "128_b64_plofi_t2lofi_nob8" "${FAIR128[@]}" --batch 64 --lane-width 64 --heads-on-card --out "$OUT/fair_128_b64_plofi_t2lofi_nob8"

# 256 b8: base vs STACK_HIFI2+hoc vs STACK_PAIR_LOFI+hoc vs STACK_PAIR_T2LOFI+hoc
run_fair "256_b8_base" "${FAIR256[@]}" --batch 8 --lane-width 8 --out "$OUT/fair_256_b8_base"

TT_BIO_LEVERS="+pair_block_fast,+trimul_t2pk,+trimul_t2_psig,+trimul_ln_fused" \
TT_BIO_T2_SBW=4 TT_BIO_T2_LN_FUSED=3 TT_BIO_T1_LN_FUSED=3 TT_BIO_T1_LN_BATCH=2 TT_BIO_T1_GATH_WR=1 \
  run_fair "256_b8_hifi2" "${FAIR256[@]}" --batch 8 --lane-width 8 --heads-on-card --out "$OUT/fair_256_b8_hifi2"

TT_BIO_LEVERS="+pair_block_lofi,+trimul_t2pk,+trimul_t2_psig,+trimul_ln_fused" \
TT_BIO_T2_SBW=4 TT_BIO_T2_LN_FUSED=3 TT_BIO_T1_LN_FUSED=3 TT_BIO_T1_LN_BATCH=2 TT_BIO_T1_GATH_WR=1 \
  run_fair "256_b8_plofi" "${FAIR256[@]}" --batch 8 --lane-width 8 --heads-on-card --out "$OUT/fair_256_b8_plofi"

TT_BIO_LEVERS="+pair_block_lofi,+trimul_t2pk,+trimul_t2_psig,+trimul_ln_fused" \
TT_BIO_T2_SBW=4 TT_BIO_T2_LN_FUSED=3 TT_BIO_T2_LOFI=1 TT_BIO_T1_LN_FUSED=3 TT_BIO_T1_LN_BATCH=2 TT_BIO_T1_GATH_WR=1 \
  run_fair "256_b8_plofi_t2lofi" "${FAIR256[@]}" --batch 8 --lane-width 8 --heads-on-card --out "$OUT/fair_256_b8_plofi_t2lofi"

# 256 b16 without trimul_t1b8 (captures BOTH bmm_res -35% AND token linear -36%!)
TT_BIO_LEVERS="+pair_block_lofi,+trimul_t2pk,+trimul_t2_psig,+trimul_ln_fused,-trimul_t1b8" \
TT_BIO_T2_SBW=4 TT_BIO_T2_LN_FUSED=3 TT_BIO_T1_LN_FUSED=3 TT_BIO_T1_LN_BATCH=2 TT_BIO_T1_GATH_WR=1 \
  run_fair "256_b16_plofi_nob8" "${FAIR256[@]}" --batch 16 --lane-width 16 --heads-on-card --out "$OUT/fair_256_b16_plofi_nob8"

TT_BIO_LEVERS="+pair_block_lofi,+trimul_t2pk,+trimul_t2_psig,+trimul_ln_fused,-trimul_t1b8" \
TT_BIO_T2_SBW=4 TT_BIO_T2_LN_FUSED=3 TT_BIO_T2_LOFI=1 TT_BIO_T1_LN_FUSED=3 TT_BIO_T1_LN_BATCH=2 TT_BIO_T1_GATH_WR=1 \
  run_fair "256_b16_plofi_t2lofi_nob8" "${FAIR256[@]}" --batch 16 --lane-width 16 --heads-on-card --out "$OUT/fair_256_b16_plofi_t2lofi_nob8"

echo "$(stamp) === Run 3 ALLDONE ==="
