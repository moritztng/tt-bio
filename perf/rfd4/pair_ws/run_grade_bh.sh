#!/usr/bin/env bash
# Book-respecting BH n=64 binder grade runner for rfn-pair-ws (`V6` ship vs `V6 + pair_block_lofi_h2`).
# Tracks `book.py` / `windows.tsv` dynamically so booking shifts do not desync START/END.
# Usage: run_grade_bh.sh <card> <owner> <out> <tree> [part]
set -euo pipefail
CARD="${1:-2}"
OWNER="${2:-rfn-pair-ws-grade-bh128}"
OUT="${3:-/home/ttuser/scratch/rfn-pair-ws/out/grade_bh128}"
TREE="${4:-/home/ttuser/scratch/rfn-pair-ws/trees/t00c5e843ee}"
HOST_SHORT="$(hostname -s)"
DEF_PART="p300c-dev"
[ "$HOST_SHORT" = "tt-quietbox" ] && DEF_PART="p150a"
PART="${5:-$DEF_PART}"
PY="${PY:-/home/ttuser/tt-bio-dev/env/bin/python}"
W="${W:-/home/ttuser/rfd4-bundle}"
SPEC128="/home/ttuser/rfn-census/inputs/pdl1-128.yaml"
SPEC512="/home/ttuser/rfn-census/inputs/pdl1-512.yaml"

mkdir -p "$OUT"
export PATH="$HOME/.local/bin:/home/ttuser/.tenstorrent-venv/bin:/home/ttuser/tt-bio-dev/env/bin:$PATH"
export TT_VISIBLE_DEVICES="$CARD"
export TT_BIO_LEASE_CARDS="$CARD"
export TT_BIO_LEASE_HOLDER="worker:$OWNER"
export TT_BIO_LEASE_TIMEOUT=2000
export TT_METAL_WATCHER_DISABLE=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export PYTHONPATH="$TREE"

stamp() { date -u +"%Y-%m-%dT%H:%M:%SZ"; }
win_bounds() {
  python3 - "$OWNER" <<'PY'
import sys
from pathlib import Path
owner = sys.argv[1]
p = Path("/home/ttuser/spd/feed/windows.tsv")
if p.exists():
    for ln in p.read_text().splitlines():
        parts = ln.split("\t")
        if len(parts) >= 3 and parts[2].strip() == owner:
            print(f"{parts[0]} {parts[1]}")
            break
PY
}

echo "$(stamp) === $OWNER armed card=$CARD part=$PART tree=$TREE ==="
WIN_SEC="${WIN_SEC:-2700}"
WIN_NOTE="${WIN_NOTE:-RFN pair-ws BH 128 b16 n=64 binder grade + 512/128 ABBA}"
END_EPOCH=0
while true; do
  read -r START_EPOCH END_EPOCH < <(win_bounds || echo "0 0")
  if [ "${END_EPOCH:-0}" -eq 0 ]; then
    echo "$(stamp) booking $OWNER not found in windows.tsv; exiting"
    exit 2
  fi
  now=$(date +%s)
  if [ "$now" -lt "$START_EPOCH" ]; then
    # Re-run `book.py add` while waiting so start moves earlier when work ahead ends early.
    if python3 /home/ttuser/spd/feed/book.py add "$OWNER" "$CARD" "$WIN_SEC" --note "$WIN_NOTE" >/dev/null 2>&1; then
      read -r START_EPOCH END_EPOCH < <(win_bounds || echo "$START_EPOCH $END_EPOCH")
    fi
  fi
  if [ "$now" -ge "$((END_EPOCH - 120))" ]; then
    echo "$(stamp) booking $OWNER nearly over ($now >= $((END_EPOCH - 120))); exiting"
    exit 2
  fi
  if [ "$now" -ge "$START_EPOCH" ]; then
    holder=$(python3 /home/ttuser/spd/feed/book.py active "$CARD" --except "$OWNER" 2>/dev/null || echo "")
    if [ -z "$holder" ]; then
      LOCK="/home/ttuser/spd_qb2_chip${CARD}.lock"
      [ "$(hostname -s)" = "tt-quietbox" ] && LOCK="/home/ttuser/spd_qb1_chip${CARD}.lock"
      exec 9>"$LOCK"
      if flock -n 9; then
        echo "$(stamp) acquired booking + flock card=$CARD window=${START_EPOCH}..${END_EPOCH}"
        break
      fi
      exec 9>&-
    else
      echo "$(stamp) waiting: card=$CARD active=$holder"
    fi
  fi
  sleep 20
done

V6_TOK="+tok_exact_clean,+tok_cond_bcast,+tok_qkvg_packed,+tok_attn_mask_fused,+tok_rms_adaln_packed,+tok_min_mm_f16,+tok_mm2d"
V6_REST="+trimul_t2pk,+trimul_t2_psig,+trimul_ln_fused,+trimul_t1b8_near,+trimul_t1_lofi,${V6_TOK}"
V6_A="+pair_block_lofi,${V6_REST}"
V6_B="+pair_block_lofi_h2,${V6_REST}"
GF=(--spec "$SPEC128" --weights "$W" --part "$PART" --shared-box --max-foreign-cores 64 --quiet-timeout 0
    --batch 16 --lane-width 16 --batches 1 --max-attempts 2 --heads-on-card)

run_leg() {
  local label="$1" lev="$2" seed="$3"
  if [ -f "$OUT/$label.done" ]; then echo "$(stamp) [skip] $label"; return 0; fi
  read -r _ END_EPOCH < <(win_bounds || echo "0 $END_EPOCH")
  local rem=$((END_EPOCH - $(date +%s) - 60))
  if [ "$rem" -lt 120 ]; then
    echo "$(stamp) [stop] $label skipped: only ${rem}s left"
    return 0
  fi
  echo "$(stamp) [grade] $label seed=$seed (rem=${rem}s)"
  timeout -s INT -k 30 "$rem" env TT_BIO_LEVERS="$lev" TT_BIO_BRES_WC=1,1 TT_BIO_OR_WFL=1 TT_BIO_TOK_MIN_MM_BH=0 \
    "$PY" "$TREE/perf/rfd4/fair/run.py" "${GF[@]}" --seed "$seed" --out "$OUT/$label" \
    && touch "$OUT/$label.done" || echo "$(stamp) [grade] $label WARN rc=$?"
}

for s in 1000 1010 1100 1110; do
  run_leg "base-$s"    "$V6_A" "$s"
  run_leg "lofi_h2-$s" "$V6_B" "$s"
done

# Optional follow-on whole-design ABBAs inside remaining window time (same card, D-rfn-252).
run_abba_leg() {
  local label="$1" lev="$2"; shift 2
  if [ -f "$OUT/$label.done" ]; then echo "$(stamp) [skip] $label"; return 0; fi
  read -r _ END_EPOCH < <(win_bounds || echo "0 $END_EPOCH")
  local rem=$((END_EPOCH - $(date +%s) - 60))
  if [ "$rem" -lt 180 ]; then
    echo "$(stamp) [stop] $label skipped: only ${rem}s left"
    return 0
  fi
  echo "$(stamp) [abba] $label (rem=${rem}s)"
  timeout -s INT -k 30 "$rem" env TT_BIO_LEVERS="$lev" TT_BIO_BRES_WC=1,1 TT_BIO_OR_WFL=1 TT_BIO_TOK_MIN_MM_BH=0 \
    "$PY" "$TREE/perf/rfd4/fair/run.py" --weights "$W" --part "$PART" --shared-box \
    --max-foreign-cores 64 --quiet-timeout 0 --seed 1000 "$@" --out "$OUT/$label" \
    && touch "$OUT/$label.done" || echo "$(stamp) [abba] $label WARN rc=$?"
}

if [ "${RUN_ABBA:-1}" = "1" ]; then
  run_abba_leg "abba_512_b4_a1" "$V6_A" --spec "$SPEC512" --batch 4 --lane-width 4 --batches 1 --max-attempts 2
  run_abba_leg "abba_512_b4_b1" "$V6_B" --spec "$SPEC512" --batch 4 --lane-width 4 --batches 1 --max-attempts 2
  run_abba_leg "abba_512_b4_b2" "$V6_B" --spec "$SPEC512" --batch 4 --lane-width 4 --batches 1 --max-attempts 2
  run_abba_leg "abba_512_b4_a2" "$V6_A" --spec "$SPEC512" --batch 4 --lane-width 4 --batches 1 --max-attempts 2
  run_abba_leg "abba_128_b64_a1" "$V6_A" --spec "$SPEC128" --batch 64 --lane-width 64 --batches 1 --max-attempts 2 --heads-on-card
  run_abba_leg "abba_128_b64_b1" "$V6_B" --spec "$SPEC128" --batch 64 --lane-width 64 --batches 1 --max-attempts 2 --heads-on-card
  run_abba_leg "abba_128_b64_b2" "$V6_B" --spec "$SPEC128" --batch 64 --lane-width 64 --batches 1 --max-attempts 2 --heads-on-card
  run_abba_leg "abba_128_b64_a2" "$V6_A" --spec "$SPEC128" --batch 64 --lane-width 64 --batches 1 --max-attempts 2 --heads-on-card
fi

echo "$(stamp) === $OWNER ALLDONE ==="
