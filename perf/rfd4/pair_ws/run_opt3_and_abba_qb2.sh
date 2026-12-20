#!/usr/bin/env bash
# Book-respecting qb2 card 0 runner for rfn-pair-ws:
#   1. Waits until booking `rfn-pair-ws-abba-qb2` starts AND card 0 flock is free.
#   2. Runs opt3_ws.py microbench (bfp8, 512 b2 / 256 b16 / 128 b64 + mean=50 probe).
#   3. Runs whole-design ONE-cell ONE-chip ABBA (D-rfn-252): V6 (`pair_block_lofi`) vs `pair_block_lofi_h2`.
#      Stops cleanly before booking end (`END - 90s`).
set -euo pipefail
CARD="${1:-0}"
OWNER="${2:-rfn-pair-ws-abba-qb2}"
START_EPOCH="${3:-1797736384}"
END_EPOCH="${4:-1797739084}"
OUT="${5:-/home/ttuser/scratch/rfn-pair-ws/out/r3_qb2}"
TREE="${6:-/home/ttuser/scratch/rfn-pair-ws/trees/tbe2e293509}"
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
export TT_BIO_LEASE_HOLDER="worker:$OWNER"
export TT_BIO_LEASE_TIMEOUT=2600
export TT_METAL_WATCHER_DISABLE=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export PYTHONPATH="$TREE"

stamp() { date -u +"%Y-%m-%dT%H:%M:%SZ"; }
echo "$(stamp) === $OWNER armed card=$CARD start=$START_EPOCH end=$END_EPOCH ==="

# Wait until our booking start AND card is not held by another owner.
while true; do
  now=$(date +%s)
  if [ "$now" -ge "$((END_EPOCH - 120))" ]; then
    echo "$(stamp) Booking window nearly over; exiting without starting."
    exit 2
  fi
  if [ "$now" -ge "$START_EPOCH" ]; then
    holder=$(python3 /home/ttuser/spd/feed/book.py active "$CARD" --except "$OWNER" 2>/dev/null || echo "")
    if [ -z "$holder" ]; then
      exec 9>/home/ttuser/spd_qb2_chip${CARD}.lock
      if flock -n 9; then
        echo "$(stamp) Acquired booking + flock on card=$CARD (load=$(cut -d' ' -f1-3 /proc/loadavg))"
        break
      fi
      exec 9>&-
    else
      echo "$(stamp) waiting: card=$CARD active=$holder"
    fi
  fi
  sleep 20
done

# 1. Opt3 microbench (~3 min, tests LN_FUSE_RSTD, WS_PB_NO_ZB_PACK, WS_PB_MIN_RECFG, WS_FC1_SRCAREG)
if [ ! -f "$OUT/opt3_bh.json" ]; then
  echo "$(stamp) [opt3_ws] start"
  timeout -s INT -k 30 420 "$PY" "$TREE/perf/rfd4/pair_ws/opt3_ws.py" \
    --mode bh --dtype bfp8 --weights "$W" --tree "$TREE" --rounds 3 --inner 6 \
    --out "$OUT/opt3_bh.json" || echo "$(stamp) [opt3_ws] WARN rc=$?"
fi

# 1b. Opt4 microbench (~3 min, tests WS_FC3_SRCAREG, WS_MM_DIRECT, WS_PACK_RECFG_OPT, WS_PB_SQ_FID=LoFi, LN_FAST_MEAN=0)
if [ ! -f "$OUT/opt4_bh.json" ]; then
  rem=$((END_EPOCH - $(date +%s) - 120))
  if [ "$rem" -ge 300 ]; then
    echo "$(stamp) [opt4_ws] start (rem=${rem}s)"
    timeout -s INT -k 30 420 "$PY" "$TREE/perf/rfd4/pair_ws/opt4_ws.py" \
      --mode bh --weights "$W" --tree "$TREE" --rounds 3 --inner 6 \
      --out "$OUT/opt4_bh.json" || echo "$(stamp) [opt4_ws] WARN rc=$?"
  fi
fi

V6_TOK="+tok_exact_clean,+tok_cond_bcast,+tok_qkvg_packed,+tok_attn_mask_fused,+tok_rms_adaln_packed,+tok_min_mm_f16,+tok_mm2d"
V6_REST="+trimul_t2pk,+trimul_t2_psig,+trimul_ln_fused,+trimul_t1b8_near,+trimul_t1_lofi,${V6_TOK}"
V6_A="+pair_block_lofi,${V6_REST}"
V6_B="+pair_block_lofi_h2,${V6_REST}"
COMMON=(--weights "$W" --part "$PART" --shared-box --max-foreign-cores 64 --quiet-timeout 0 --seed 1000)

run_fair() {
  local label="$1" lev="$2" min_rem="$3"; shift 3
  if [ -f "$OUT/$label.done" ]; then echo "$(stamp) [skip] $label"; return 0; fi
  local rem=$((END_EPOCH - $(date +%s) - 60))
  if [ "$rem" -lt "$min_rem" ]; then
    echo "$(stamp) [stop] $label skipped: only ${rem}s left in booking (need ${min_rem}s)"
    return 0
  fi
  echo "$(stamp) [fair] $label (rem=${rem}s)"
  timeout -s INT -k 60 "$rem" env TT_BIO_LEVERS="$lev" TT_BIO_BRES_WC=1,1 TT_BIO_OR_WFL=1 TT_BIO_TOK_MIN_MM_BH=0 \
    "$PY" "$TREE/perf/rfd4/fair/run.py" "${COMMON[@]}" "$@" --out "$OUT/$label" \
    && touch "$OUT/$label.done" || echo "$(stamp) [fair] $label WARN rc=$?"
}

# 2. Whole-design ABBA: 256 b32 l16 (~5 min/leg with batches=2), 512 b4 (~2.5 min/leg), 128 b64 (~2.5 min/leg)
run_fair "256_b32_l16_a1" "$V6_A" 240 --spec "$SPEC256" --batch 32 --lane-width 16 --heads-on-card --batches 2
run_fair "256_b32_l16_b1" "$V6_B" 240 --spec "$SPEC256" --batch 32 --lane-width 16 --heads-on-card --batches 2
run_fair "256_b32_l16_b2" "$V6_B" 240 --spec "$SPEC256" --batch 32 --lane-width 16 --heads-on-card --batches 2
run_fair "256_b32_l16_a2" "$V6_A" 240 --spec "$SPEC256" --batch 32 --lane-width 16 --heads-on-card --batches 2

run_fair "512_b4_a1" "$V6_A" 150 --spec "$SPEC512" --batch 4 --lane-width 4 --batches 2
run_fair "512_b4_b1" "$V6_B" 150 --spec "$SPEC512" --batch 4 --lane-width 4 --batches 2
run_fair "512_b4_b2" "$V6_B" 150 --spec "$SPEC512" --batch 4 --lane-width 4 --batches 2
run_fair "512_b4_a2" "$V6_A" 150 --spec "$SPEC512" --batch 4 --lane-width 4 --batches 2

run_fair "128_b64_a1" "$V6_A" 150 --spec "$SPEC128" --batch 64 --lane-width 64 --heads-on-card --batches 2
run_fair "128_b64_b1" "$V6_B" 150 --spec "$SPEC128" --batch 64 --lane-width 64 --heads-on-card --batches 2
run_fair "128_b64_b2" "$V6_B" 150 --spec "$SPEC128" --batch 64 --lane-width 64 --heads-on-card --batches 2
run_fair "128_b64_a2" "$V6_A" 150 --spec "$SPEC128" --batch 64 --lane-width 64 --heads-on-card --batches 2

echo "$(stamp) === $OWNER ALLDONE ==="
