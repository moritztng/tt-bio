#!/usr/bin/env bash
set -euo pipefail
CARD="${1:-0}"
OUT="${2:-/home/ttuser/scratch/rfn-bh-small/out6}"
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
PY="${PY:-/home/ttuser/tt-bio-dev/env/bin/python}"
W="${W:-/home/ttuser/rfd4-bundle}"
SPEC128="${SPEC128:-/home/ttuser/rfn-census/inputs/pdl1-128.yaml}"
SPEC256="${SPEC256:-/home/ttuser/rfn-census/inputs/pdl1-256.yaml}"

mkdir -p "$OUT"
export PATH="$HOME/.local/bin:/home/ttuser/.tenstorrent-venv/bin:/home/ttuser/tt-bio-dev/env/bin:$PATH"
export TT_VISIBLE_DEVICES="$CARD"
export TT_BIO_LEASE_CARDS="$CARD"
export TT_BIO_LEASE_HOLDER="worker:rfn-bh-small-r6"
export PYTHONPATH="$ROOT"
export TT_METAL_WATCHER_DISABLE=1
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export MKL_NUM_THREADS=4

stamp() { date -u +"%Y-%m-%dT%H:%M:%SZ"; }

echo "$(stamp) === Run 6 start host=$(hostname) card=$CARD sha=$(git -C "$ROOT" rev-parse --short HEAD 2>/dev/null || echo synced) load=$(cut -d' ' -f1-3 /proc/loadavg) ==="

# 1. Wave v5 token + BH T1/T2 tuning + stage-skip ablations (~15-20 min)
timeout -s INT -k 60 1800 "$PY" "$ROOT/perf/rfd4/g2small/probe_run6.py" \
  --weights "$W" \
  --part1 128:64,256:16,128:32,256:8,128:128,256:32 \
  --part2 128:64,256:16 \
  --reps 6 --out-dir "$OUT" \
  || echo "$(stamp) [1] probe_run6 WARN rc=$?"

# 1b. Full-design gap diagnosis (prepare/launch/collect/complete/sampler) + trunk_trace check (~6 min)
COMMON_ENV=(TT_BIO_T2_SBW=4 TT_BIO_T2_LN_FUSED=3 TT_BIO_T2_ZW=1 TT_BIO_T1_LN_FUSED=3 TT_BIO_T1_LN_BATCH=0 TT_BIO_T1_GATH_WR=1)
V6_TOK="+tok_exact_clean,+tok_cond_bcast,+tok_qkvg_packed,+tok_attn_mask_fused,+tok_rms_adaln_packed,+tok_min_mm_f16,+tok_mm2d"
V6_MM2D="+tok_exact_clean,+tok_cond_bcast,+tok_qkvg_packed,+tok_attn_mask_fused,+tok_rms_adaln_packed,+tok_mm2d"
V6_LOFI="+pair_block_lofi,+trimul_t2pk,+trimul_t2_psig,+trimul_ln_fused,+trimul_t1b8_near,+trimul_t1_lofi"
V6_HIFI2="+pair_block_fast,+trimul_t2pk,+trimul_t2_psig,+trimul_ln_fused,+trimul_t1b8_near"

echo "$(stamp) [gap_diag] 128 b64 eager vs trunk_trace"
timeout -s INT -k 60 300 env "${COMMON_ENV[@]}" "$PY" "$ROOT/perf/rfd4/g2small/gap_diag.py" \
  --spec "$SPEC128" --weights "$W" --batch 64 --levers "${V6_LOFI},${V6_TOK}" --heads-on-card --out "$OUT/gap_128_b64_eager.json" \
  || echo "$(stamp) [gap_diag] 128_b64_eager WARN rc=$?"
timeout -s INT -k 60 300 env "${COMMON_ENV[@]}" "$PY" "$ROOT/perf/rfd4/g2small/gap_diag.py" \
  --spec "$SPEC128" --weights "$W" --batch 64 --levers "${V6_LOFI},${V6_TOK},+trunk_trace" --heads-on-card --out "$OUT/gap_128_b64_trace.json" \
  || echo "$(stamp) [gap_diag] 128_b64_trace WARN rc=$?"
echo "$(stamp) [gap_diag] 256 b16 eager vs trunk_trace"
timeout -s INT -k 60 300 env "${COMMON_ENV[@]}" "$PY" "$ROOT/perf/rfd4/g2small/gap_diag.py" \
  --spec "$SPEC256" --weights "$W" --batch 16 --levers "${V6_LOFI},${V6_TOK}" --heads-on-card --out "$OUT/gap_256_b16_eager.json" \
  || echo "$(stamp) [gap_diag] 256_b16_eager WARN rc=$?"
timeout -s INT -k 60 300 env "${COMMON_ENV[@]}" "$PY" "$ROOT/perf/rfd4/g2small/gap_diag.py" \
  --spec "$SPEC256" --weights "$W" --batch 16 --levers "${V6_LOFI},${V6_TOK},+trunk_trace" --heads-on-card --out "$OUT/gap_256_b16_trace.json" \
  || echo "$(stamp) [gap_diag] 256_b16_trace WARN rc=$?"

# 2. Whole-design fair/run.py paired A/B with V6 stack (including fixed trimul_t1b8_near at 128 b128 & 256 b32!)
PART="${PART:-p150a-dev}"
FAIR128=(--spec "$SPEC128" --weights "$W" --part "$PART" --batches 3 --shared-box --max-foreign-cores 64 --quiet-timeout 0)
FAIR256=(--spec "$SPEC256" --weights "$W" --part "$PART" --batches 3 --shared-box --max-foreign-cores 64 --quiet-timeout 0)

run_fair() {
  local label="$1"; shift
  local -a envs=()
  while [ "$#" -gt 0 ] && [ "$1" != "--" ]; do
    envs+=("$1"); shift
  done
  [ "$#" -gt 0 ] && shift
  echo "$(stamp) [fair] $label"
  timeout -s INT -k 60 600 env "${envs[@]}" "$PY" "$ROOT/perf/rfd4/fair/run.py" "$@" \
    || echo "$(stamp) [fair] $label WARN rc=$?"
}

# Paired base + V6 at 128 b32/b64/b128 and 256 b8/b16/b32
run_fair "128_b32_base" -- "${FAIR128[@]}" --batch 32 --lane-width 32 --out "$OUT/fair_128_b32_base"
run_fair "128_b64_v6_minmm" "${COMMON_ENV[@]}" TT_BIO_LEVERS="${V6_LOFI},${V6_TOK}" \
  -- "${FAIR128[@]}" --batch 64 --lane-width 64 --heads-on-card --out "$OUT/fair_128_b64_v6_minmm"
run_fair "128_b64_v6_mm2d" "${COMMON_ENV[@]}" TT_BIO_LEVERS="${V6_LOFI},${V6_MM2D}" \
  -- "${FAIR128[@]}" --batch 64 --lane-width 64 --heads-on-card --out "$OUT/fair_128_b64_v6_mm2d"
run_fair "128_b64_v6_hifi2" "${COMMON_ENV[@]}" TT_BIO_LEVERS="${V6_HIFI2},${V6_TOK}" \
  -- "${FAIR128[@]}" --batch 64 --lane-width 64 --heads-on-card --out "$OUT/fair_128_b64_v6_hifi2"
run_fair "128_b128_v6_minmm" "${COMMON_ENV[@]}" TT_BIO_LEVERS="${V6_LOFI},${V6_TOK}" \
  -- "${FAIR128[@]}" --batch 128 --lane-width 128 --heads-on-card --out "$OUT/fair_128_b128_v6_minmm"

run_fair "256_b8_base" -- "${FAIR256[@]}" --batch 8 --lane-width 8 --out "$OUT/fair_256_b8_base"
run_fair "256_b16_v6_minmm" "${COMMON_ENV[@]}" TT_BIO_LEVERS="${V6_LOFI},${V6_TOK}" \
  -- "${FAIR256[@]}" --batch 16 --lane-width 16 --heads-on-card --out "$OUT/fair_256_b16_v6_minmm"
run_fair "256_b16_v6_mm2d" "${COMMON_ENV[@]}" TT_BIO_LEVERS="${V6_LOFI},${V6_MM2D}" \
  -- "${FAIR256[@]}" --batch 16 --lane-width 16 --heads-on-card --out "$OUT/fair_256_b16_v6_mm2d"
run_fair "256_b16_v6_hifi2" "${COMMON_ENV[@]}" TT_BIO_LEVERS="${V6_HIFI2},${V6_TOK}" \
  -- "${FAIR256[@]}" --batch 16 --lane-width 16 --heads-on-card --out "$OUT/fair_256_b16_v6_hifi2"
run_fair "256_b32_v6_minmm" "${COMMON_ENV[@]}" TT_BIO_LEVERS="${V6_LOFI},${V6_TOK}" \
  -- "${FAIR256[@]}" --batch 32 --lane-width 32 --heads-on-card --out "$OUT/fair_256_b32_v6_minmm"

echo "$(stamp) === Run 6 ALLDONE ==="
