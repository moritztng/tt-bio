#!/usr/bin/env bash
# Whole-design ONE-cell ONE-chip ABBA on qb2 (D-rfn-252) comparing:
#   A: V6 ship (`+pair_block_lofi`)
#   B: V6 + `pair_block_lofi_h2` (HiFi2 LN/PB + bf16 xc/tmp/var/rstd/sq + invc tile + no redundant pb reconfig)
# Cells: 256 b32 l16, 128 b64, 512 b4 (same card, AICLK sampled during every fold by fair/run.py).
set -euo pipefail
CARD="${1:-0}"
OUT="${2:-/home/ttuser/scratch/rfn-pair-ws/out/abba_qb2}"
TREE="${3:-/home/ttuser/scratch/rfn-pair-ws/trees/t7801a23ad6}"
PY="${PY:-/home/ttuser/tt-bio-dev/env/bin/python}"
W="${W:-/home/ttuser/rfd4-bundle}"
SPEC128="/home/ttuser/rfn-census/inputs/pdl1-128.yaml"
SPEC256="/home/ttuser/rfn-census/inputs/pdl1-256.yaml"
SPEC512="/home/ttuser/rfn-census/inputs/pdl1-512.yaml"
PART="p300c-dev"

mkdir -p "$OUT"
export PATH="$HOME/.local/bin:/home/ttuser/.tenstorrent-venv/bin:/home/ttuser/tt-bio-dev/env/bin:$PATH"
export TT_VISIBLE_DEVICES="$CARD"
export TT_BIO_LEASE_CARDS="$CARD"
export TT_BIO_LEASE_HOLDER="worker:rfn-pair-ws-abba-qb2"
export TT_BIO_LEASE_TIMEOUT=2700
export TT_METAL_WATCHER_DISABLE=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export PYTHONPATH="$TREE"

stamp() { date -u +"%Y-%m-%dT%H:%M:%SZ"; }
echo "$(stamp) === rfn-pair-ws ABBA qb2 start card=$CARD load=$(cut -d" " -f1-3 /proc/loadavg) ==="

V6_TOK="+tok_exact_clean,+tok_cond_bcast,+tok_qkvg_packed,+tok_attn_mask_fused,+tok_rms_adaln_packed,+tok_min_mm_f16,+tok_mm2d"
V6_REST="+trimul_t2pk,+trimul_t2_psig,+trimul_ln_fused,+trimul_t1b8_near,+trimul_t1_lofi,${V6_TOK}"
V6_A="+pair_block_lofi,${V6_REST}"
V6_B="+pair_block_lofi_h2,${V6_REST}"

COMMON=(--weights "$W" --part "$PART" --shared-box --max-foreign-cores 64 --quiet-timeout 0 --seed 1000)

run_fair() {
  local label="$1" lev="$2"; shift 2
  if [ -f "$OUT/$label.done" ]; then echo "$(stamp) [skip] $label"; return 0; fi
  echo "$(stamp) [fair] $label"
  timeout -s INT -k 60 1200 env TT_BIO_LEVERS="$lev" TT_BIO_BRES_WC=1,1 TT_BIO_OR_WFL=1 TT_BIO_TOK_MIN_MM_BH=0 \
    "$PY" "$TREE/perf/rfd4/fair/run.py" "${COMMON[@]}" "$@" --out "$OUT/$label" \
    && touch "$OUT/$label.done" || echo "$(stamp) [fair] $label WARN rc=$?"
}

exec 9>/home/ttuser/spd_qb2_chip${CARD}.lock
flock -n 9 || { echo "$(stamp) chip$CARD lock busy"; exit 1; }

# 256 b32 l16 ABBA
run_fair "256_b32_l16_a1" "$V6_A" --spec "$SPEC256" --batch 32 --lane-width 16 --heads-on-card --batches 3
run_fair "256_b32_l16_b1" "$V6_B" --spec "$SPEC256" --batch 32 --lane-width 16 --heads-on-card --batches 3
run_fair "256_b32_l16_b2" "$V6_B" --spec "$SPEC256" --batch 32 --lane-width 16 --heads-on-card --batches 3
run_fair "256_b32_l16_a2" "$V6_A" --spec "$SPEC256" --batch 32 --lane-width 16 --heads-on-card --batches 3

# 128 b64 ABBA
run_fair "128_b64_a1" "$V6_A" --spec "$SPEC128" --batch 64 --lane-width 64 --heads-on-card --batches 3
run_fair "128_b64_b1" "$V6_B" --spec "$SPEC128" --batch 64 --lane-width 64 --heads-on-card --batches 3
run_fair "128_b64_b2" "$V6_B" --spec "$SPEC128" --batch 64 --lane-width 64 --heads-on-card --batches 3
run_fair "128_b64_a2" "$V6_A" --spec "$SPEC128" --batch 64 --lane-width 64 --heads-on-card --batches 3

# 512 b4 ABBA
run_fair "512_b4_a1" "$V6_A" --spec "$SPEC512" --batch 4 --lane-width 4 --batches 2
run_fair "512_b4_b1" "$V6_B" --spec "$SPEC512" --batch 4 --lane-width 4 --batches 2
run_fair "512_b4_b2" "$V6_B" --spec "$SPEC512" --batch 4 --lane-width 4 --batches 2
run_fair "512_b4_a2" "$V6_A" --spec "$SPEC512" --batch 4 --lane-width 4 --batches 2

echo "$(stamp) === rfn-pair-ws ABBA qb2 ALLDONE ==="
