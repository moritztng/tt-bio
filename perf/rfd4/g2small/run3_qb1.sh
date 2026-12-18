#!/usr/bin/env bash
set -euo pipefail
CARD="${1:-3}"
OUT="${2:-/tmp/rfn_g2small_out3}"
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
PY="$HOME/tt-bio/.venv/bin/python"
W="$HOME/tt-bio/weights/rfd4/proteina_v1.6_dfs_200M_notri.pt"
SPEC="$ROOT/perf/rfd4/fair/spec_128_256.json"

mkdir -p "$OUT"
export TT_VISIBLE_DEVICES="$CARD"
export TT_METAL_WATCHER_DISABLE=1
export OMP_NUM_THREADS=1

echo "=== $(date -u +%FT%TZ) Run 3 start card=$CARD sha=$(git -C "$ROOT" rev-parse --short HEAD 2>/dev/null || echo c866d71acf) ==="

# 1. Traced single-pass lever & full-stack screen across all 4 cells (~12-14 min)
"$PY" "$ROOT/perf/rfd4/g2small/probe_run3.py" --n 128 --batch 32 --weights "$W" --out "$OUT/probe_128_b32.json" --reps 18
"$PY" "$ROOT/perf/rfd4/g2small/probe_run3.py" --n 256 --batch 8  --weights "$W" --out "$OUT/probe_256_b8.json"  --reps 18
"$PY" "$ROOT/perf/rfd4/g2small/probe_run3.py" --n 128 --batch 64 --weights "$W" --out "$OUT/probe_128_b64.json" --reps 14
"$PY" "$ROOT/perf/rfd4/g2small/probe_run3.py" --n 256 --batch 16 --weights "$W" --out "$OUT/probe_256_b16.json" --reps 14 --t1-abl

# 2. Whole-design fair/run.py A/B on the unified stacks (+heads-on-card)
SPEC128="$OUT/spec_128.json"
cat > "$SPEC128" <<'JSON'
{"sizes": [{"name": "len128", "length": 128, "ceiling": 64}]}
JSON
SPEC256="$OUT/spec_256.json"
cat > "$SPEC256" <<'JSON'
{"sizes": [{"name": "len256", "length": 256, "ceiling": 16}]}
JSON

FAIR128=(--spec "$SPEC128" --weights "$W" --part p150a --batches 3 --max-foreign-cores 32 --shared-box)
FAIR256=(--spec "$SPEC256" --weights "$W" --part p150a --batches 3 --max-foreign-cores 32 --shared-box)

# 128 b32: base vs STACK_HIFI2+hoc vs STACK_PAIR_LOFI+hoc
"$PY" "$ROOT/perf/rfd4/fair/run.py" "${FAIR128[@]}" --batch 32 --out "$OUT/fair_128_b32_base.jsonl"

TT_BIO_LEVERS="+pair_block_fast,+trimul_t2pk,+trimul_t2_psig" \
TT_BIO_T2_SBW=4 TT_BIO_T2_LN_FUSED=1 TT_BIO_T1_LN_FUSED=1 TT_BIO_T1_LN_BATCH=2 TT_BIO_T1_GATH_WR=1 \
"$PY" "$ROOT/perf/rfd4/fair/run.py" "${FAIR128[@]}" --batch 32 --heads-on-card --out "$OUT/fair_128_b32_hifi2.jsonl"

TT_BIO_LEVERS="+pair_block_lofi,+trimul_t2pk,+trimul_t2_psig" \
TT_BIO_T2_SBW=4 TT_BIO_T2_LN_FUSED=1 TT_BIO_T1_LN_FUSED=1 TT_BIO_T1_LN_BATCH=2 TT_BIO_T1_GATH_WR=1 \
"$PY" "$ROOT/perf/rfd4/fair/run.py" "${FAIR128[@]}" --batch 32 --heads-on-card --out "$OUT/fair_128_b32_plofi.jsonl"

# 256 b8: base vs STACK_HIFI2+hoc vs STACK_PAIR_LOFI+hoc
"$PY" "$ROOT/perf/rfd4/fair/run.py" "${FAIR256[@]}" --batch 8 --out "$OUT/fair_256_b8_base.jsonl"

TT_BIO_LEVERS="+pair_block_fast,+trimul_t2pk,+trimul_t2_psig" \
TT_BIO_T2_SBW=4 TT_BIO_T2_LN_FUSED=1 TT_BIO_T1_LN_FUSED=1 TT_BIO_T1_LN_BATCH=2 TT_BIO_T1_GATH_WR=1 \
"$PY" "$ROOT/perf/rfd4/fair/run.py" "${FAIR256[@]}" --batch 8 --heads-on-card --out "$OUT/fair_256_b8_hifi2.jsonl"

TT_BIO_LEVERS="+pair_block_lofi,+trimul_t2pk,+trimul_t2_psig" \
TT_BIO_T2_SBW=4 TT_BIO_T2_LN_FUSED=1 TT_BIO_T1_LN_FUSED=1 TT_BIO_T1_LN_BATCH=2 TT_BIO_T1_GATH_WR=1 \
"$PY" "$ROOT/perf/rfd4/fair/run.py" "${FAIR256[@]}" --batch 8 --heads-on-card --out "$OUT/fair_256_b8_plofi.jsonl"

# 256 b16: STACK_PAIR_LOFI+hoc (with and without trimul_t1b8)
TT_BIO_LEVERS="+pair_block_lofi,+trimul_t2pk,+trimul_t2_psig" \
TT_BIO_T2_SBW=4 TT_BIO_T2_LN_FUSED=1 TT_BIO_T1_LN_FUSED=1 TT_BIO_T1_LN_BATCH=2 TT_BIO_T1_GATH_WR=1 \
"$PY" "$ROOT/perf/rfd4/fair/run.py" "${FAIR256[@]}" --batch 16 --heads-on-card --out "$OUT/fair_256_b16_plofi.jsonl"

TT_BIO_LEVERS="+pair_block_lofi,+trimul_t2pk,+trimul_t2_psig,-trimul_t1b8" \
TT_BIO_T2_SBW=4 TT_BIO_T2_LN_FUSED=1 TT_BIO_T1_LN_FUSED=1 TT_BIO_T1_LN_BATCH=2 TT_BIO_T1_GATH_WR=1 \
"$PY" "$ROOT/perf/rfd4/fair/run.py" "${FAIR256[@]}" --batch 16 --heads-on-card --out "$OUT/fair_256_b16_plofi_nob8.jsonl"

# 128 b64: STACK_PAIR_LOFI+hoc without trimul_t1b8
TT_BIO_LEVERS="+pair_block_lofi,+trimul_t2pk,+trimul_t2_psig,-trimul_t1b8" \
TT_BIO_T2_SBW=4 TT_BIO_T2_LN_FUSED=1 TT_BIO_T1_LN_FUSED=1 TT_BIO_T1_LN_BATCH=2 TT_BIO_T1_GATH_WR=1 \
"$PY" "$ROOT/perf/rfd4/fair/run.py" "${FAIR128[@]}" --batch 64 --heads-on-card --out "$OUT/fair_128_b64_plofi_nob8.jsonl"

echo "=== $(date -u +%FT%TZ) Run 3 DONE ==="
