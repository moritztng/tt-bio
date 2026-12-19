#!/usr/bin/env bash
set -euo pipefail
CARD="${1:-3}"
OUT="${2:-/home/ttuser/scratch/rfn-bh-small/out4}"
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

echo "$(stamp) === Run 4 start card=$CARD sha=$(git -C "$ROOT" rev-parse --short HEAD 2>/dev/null || echo merged) load=$(cut -d' ' -f1-3 /proc/loadavg) ==="

# 1. Single-process traced probe across 128 b32, 256 b8, 128 b64, 256 b16 (~15-18 min)
timeout -s INT -k 60 1800 "$PY" "$ROOT/perf/rfd4/g2small/probe_run4.py" \
  --weights "$W" --cases 128:32,256:8,128:64,256:16 --reps 14 --out-dir "$OUT" \
  || echo "$(stamp) [1] probe_run4 WARN rc=$?"

# Select winning token levers from probe_128_b32.json + probe_256_b8.json automatically
TOK_WIN="$("$PY" - "$OUT" <<'PY'
import json, sys
from pathlib import Path
out = Path(sys.argv[1])
cands = [
    ("tok_exact_clean", "+tok_exact_clean"),
    ("tok_qkv_packed", "+tok_qkv_packed"),
    ("tok_mm2d", "+tok_mm2d"),
    ("tok_attn_mask", "+tok_attn_mask_fused"),
    ("tok_rms_adaln", "+tok_rms_adaln"),
]
wins = []
for name, flag in cands:
    ok = True
    gain = 0.0
    for fn in ("probe_128_b32.json", "probe_256_b8.json"):
        p = out / fn
        if not p.exists():
            ok = False; break
        cases = {c["name"]: c for c in json.loads(p.read_text()).get("cases", [])}
        c = cases.get(name)
        if not c or "error" in c or c.get("delta_ms", 0) > 0.5:
            ok = False; break
        gain += -float(c.get("delta_ms", 0))
    if ok and gain > 0.5:
        wins.append(flag)
print(",".join(wins))
PY
)"
echo "$(stamp) [auto] selected winning token levers: '${TOK_WIN}'"

# 2. Whole-design fair/run.py A/B on the verified stacks (+heads-on-card, NO T1_LN_BATCH=2!)
FAIR128=(--spec "$SPEC128" --weights "$W" --part p150a-dev --batches 3 --shared-box --max-foreign-cores 64 --quiet-timeout 0)
FAIR256=(--spec "$SPEC256" --weights "$W" --part p150a-dev --batches 3 --shared-box --max-foreign-cores 64 --quiet-timeout 0)

run_fair() {
  local label="$1"; shift
  echo "$(stamp) [fair] $label"
  timeout -s INT -k 60 600 "$PY" "$ROOT/perf/rfd4/fair/run.py" "$@" \
    || echo "$(stamp) [fair] $label WARN rc=$?"
}

add_tok() {
  local base="$1"
  if [ -n "$TOK_WIN" ]; then echo "${base},${TOK_WIN}"; else echo "$base"; fi
}

COMMON_ENV=(TT_BIO_T2_SBW=4 TT_BIO_T2_LN_FUSED=3 TT_BIO_T2_ZW=1 TT_BIO_T1_LN_FUSED=3 TT_BIO_T1_GATH_WR=1)

# 128 b32: base vs hifi2 vs plofi vs plofi_t2lofi
run_fair "128_b32_base" "${FAIR128[@]}" --batch 32 --lane-width 32 --out "$OUT/fair_128_b32_base"

env "${COMMON_ENV[@]}" TT_BIO_LEVERS="$(add_tok "+pair_block_fast,+trimul_t2pk,+trimul_t2_psig,+trimul_ln_fused")" \
  run_fair "128_b32_hifi2" "${FAIR128[@]}" --batch 32 --lane-width 32 --heads-on-card --out "$OUT/fair_128_b32_hifi2"

env "${COMMON_ENV[@]}" TT_BIO_LEVERS="$(add_tok "+pair_block_lofi,+trimul_t2pk,+trimul_t2_psig,+trimul_ln_fused")" \
  run_fair "128_b32_plofi" "${FAIR128[@]}" --batch 32 --lane-width 32 --heads-on-card --out "$OUT/fair_128_b32_plofi"

env "${COMMON_ENV[@]}" TT_BIO_T2_LOFI=1 TT_BIO_LEVERS="$(add_tok "+pair_block_lofi,+trimul_t2pk,+trimul_t2_psig,+trimul_ln_fused")" \
  run_fair "128_b32_plofi_t2lofi" "${FAIR128[@]}" --batch 32 --lane-width 32 --heads-on-card --out "$OUT/fair_128_b32_plofi_t2lofi"

# 128 b64: plofi (with B8+GATH_WR) vs plofi_nob8 (-trimul_t1b8)
env "${COMMON_ENV[@]}" TT_BIO_LEVERS="$(add_tok "+pair_block_lofi,+trimul_t2pk,+trimul_t2_psig,+trimul_ln_fused")" \
  run_fair "128_b64_plofi_b8" "${FAIR128[@]}" --batch 64 --lane-width 64 --heads-on-card --out "$OUT/fair_128_b64_plofi_b8"

env "${COMMON_ENV[@]}" TT_BIO_LEVERS="$(add_tok "+pair_block_lofi,+trimul_t2pk,+trimul_t2_psig,+trimul_ln_fused,-trimul_t1b8")" \
  run_fair "128_b64_plofi_nob8" "${FAIR128[@]}" --batch 64 --lane-width 64 --heads-on-card --out "$OUT/fair_128_b64_plofi_nob8"

# 256 b8: base vs hifi2 vs plofi vs plofi_t2lofi
run_fair "256_b8_base" "${FAIR256[@]}" --batch 8 --lane-width 8 --out "$OUT/fair_256_b8_base"

env "${COMMON_ENV[@]}" TT_BIO_LEVERS="$(add_tok "+pair_block_fast,+trimul_t2pk,+trimul_t2_psig,+trimul_ln_fused")" \
  run_fair "256_b8_hifi2" "${FAIR256[@]}" --batch 8 --lane-width 8 --heads-on-card --out "$OUT/fair_256_b8_hifi2"

env "${COMMON_ENV[@]}" TT_BIO_LEVERS="$(add_tok "+pair_block_lofi,+trimul_t2pk,+trimul_t2_psig,+trimul_ln_fused")" \
  run_fair "256_b8_plofi" "${FAIR256[@]}" --batch 8 --lane-width 8 --heads-on-card --out "$OUT/fair_256_b8_plofi"

env "${COMMON_ENV[@]}" TT_BIO_T2_LOFI=1 TT_BIO_LEVERS="$(add_tok "+pair_block_lofi,+trimul_t2pk,+trimul_t2_psig,+trimul_ln_fused")" \
  run_fair "256_b8_plofi_t2lofi" "${FAIR256[@]}" --batch 8 --lane-width 8 --heads-on-card --out "$OUT/fair_256_b8_plofi_t2lofi"

# 256 b16: plofi (with B8+GATH_WR) vs plofi_nob8 (-trimul_t1b8)
env "${COMMON_ENV[@]}" TT_BIO_LEVERS="$(add_tok "+pair_block_lofi,+trimul_t2pk,+trimul_t2_psig,+trimul_ln_fused")" \
  run_fair "256_b16_plofi_b8" "${FAIR256[@]}" --batch 16 --lane-width 16 --heads-on-card --out "$OUT/fair_256_b16_plofi_b8"

env "${COMMON_ENV[@]}" TT_BIO_LEVERS="$(add_tok "+pair_block_lofi,+trimul_t2pk,+trimul_t2_psig,+trimul_ln_fused,-trimul_t1b8")" \
  run_fair "256_b16_plofi_nob8" "${FAIR256[@]}" --batch 16 --lane-width 16 --heads-on-card --out "$OUT/fair_256_b16_plofi_nob8"

echo "$(stamp) === Run 4 ALLDONE ==="
