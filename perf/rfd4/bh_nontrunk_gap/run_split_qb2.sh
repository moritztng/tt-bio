#!/usr/bin/env bash
# Detached Phase 2 synced phase-split attribution runner for rfn-bh-nontrunk-gap on qb2.
# Runs split.py (--sync-stages) across 512 b4 l4, 256 b32 l16/l32, and 128 b128 l64/l128,
# plus bare runs on 256 b32 l16/l32 and 128 b128 l64/l128 to compare lane_width directly.
set -euo pipefail

CARD="${1:-1}"
OWNER="${2:-rfn-bh-nontrunk-gap-split}"
DUR_S="${3:-2400}"
BASE_DIR="/home/ttuser/scratch/rfn-bh-nontrunk-gap"
ROOT="$BASE_DIR/tree"
OUT="$BASE_DIR/out_split_c${CARD}"
PY="/home/ttuser/tt-bio-dev/env/bin/python"
W="/home/ttuser/rfd4-bundle"
INP="/home/ttuser/rfn-census/inputs"

mkdir -p "$OUT"
export PATH="$HOME/.local/bin:/home/ttuser/.tenstorrent-venv/bin:/home/ttuser/tt-bio-dev/env/bin:$PATH"
export PYTHONPATH="$ROOT"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
unset TT_BIO_LEVERS

stamp() { date -u +"%Y-%m-%dT%H:%M:%SZ"; }

if [ -f "$HOME/.coworker/state/cardblock-qb2-${CARD}" ]; then
  echo "$(stamp) REFUSING blocked card: cardblock-qb2-${CARD}" >&2
  exit 75
fi

echo "$(stamp) === $OWNER start host=$(hostname) card=$CARD sha=$(cat "$ROOT/TREE_SHA" 2>/dev/null || echo unknown) ==="

# Wait until our booking starts (re-running book.py add moves earlier if ahead finishes early).
read -r B_START B_END < <(python3 "$HOME/spd/feed/book.py" add "$OWNER" "$CARD" "$DUR_S" --note "rfn-bh-nontrunk-gap Phase 2 split attribution")
echo "$(stamp) booked card=$CARD start=$B_START ($(date -u -d "@$B_START" +%H:%M:%SZ)) end=$B_END ($(date -u -d "@$B_END" +%H:%M:%SZ))"

trap 'rc=$?; echo "$rc" > "$OUT/run.exit"; python3 "$HOME/spd/feed/book.py" rm "$OWNER" 2>/dev/null || true; echo "$(stamp) === $OWNER exit rc=$rc ==="' EXIT

while true; do
  NOW=$(date +%s)
  if [ "$NOW" -ge "$B_START" ]; then
    break
  fi
  WAIT=$((B_START - NOW))
  if [ "$WAIT" -gt 120 ]; then WAIT=120; fi
  sleep "$WAIT"
  read -r B_START B_END < <(python3 "$HOME/spd/feed/book.py" add "$OWNER" "$CARD" "$DUR_S" --note "rfn-bh-nontrunk-gap Phase 2 split attribution")
  echo "$(stamp) wait-refresh start=$B_START ($(date -u -d "@$B_START" +%H:%M:%SZ))"
done

export TT_VISIBLE_DEVICES="$CARD"
export TT_BIO_LEASE_CARDS="$CARD"
export TT_BIO_LEASE_HOLDER="worker:${OWNER}-qb2"
export TT_METAL_WATCHER_DISABLE=1
export TT_BIO_LEASE_TIMEOUT=1500

exec 9>"$HOME/spd_qb2_chip${CARD}.lock"
flock -w 600 9 || { echo "$(stamp) ERROR: could not acquire chip${CARD} flock" >&2; exit 2; }
echo "$(stamp) acquired flock chip${CARD}"

run_case() {
  local label="$1" spec="$2" batch="$3" lw="$4" mode="$5"
  local dir="$OUT/$label"
  if [ -f "$OUT/$label.done" ]; then
    echo "$(stamp) [skip done] $label"
    return 0
  fi
  rm -rf "$dir" && mkdir -p "$dir"
  local extra=()
  if [ "$mode" = "sync" ]; then
    extra+=(--sync-stages)
  fi
  echo "$(stamp) [split] $label spec=$spec batch=$batch lw=$lw mode=$mode"
  if timeout -s INT -k 60 600 "$PY" "$ROOT/perf/rfd4/bh_nontrunk_gap/split.py" \
      --spec "$INP/$spec" \
      --weights "$W" \
      --out "$dir" \
      --batch "$batch" \
      --lane-width "$lw" \
      "${extra[@]}" > "$dir/run.log" 2>&1; then
    echo "$(stamp) [ok] $label"
    touch "$OUT/$label.done"
  else
    local rc=$?
    echo "$(stamp) [FAIL rc=$rc] $label (see $dir/run.log)"
    tail -n 20 "$dir/run.log" || true
  fi
}

# Synced attribution across all 3 shapes + lane_width comparison
run_case "sync_512_b4_l4"    "pdl1-512.yaml" 4   4   sync
run_case "sync_256_b32_l16"  "pdl1-256.yaml" 32  16  sync
run_case "sync_256_b32_l32"  "pdl1-256.yaml" 32  32  sync
run_case "sync_128_b128_l64" "pdl1-128.yaml" 128 64  sync
run_case "sync_128_b128_l128" "pdl1-128.yaml" 128 128 sync

# Bare whole-design comparison for lane_width=b/2 vs lane_width=b
run_case "bare_256_b32_l16"  "pdl1-256.yaml" 32  16  bare
run_case "bare_256_b32_l32"  "pdl1-256.yaml" 32  32  bare
run_case "bare_128_b128_l64" "pdl1-128.yaml" 128 64  bare
run_case "bare_128_b128_l128" "pdl1-128.yaml" 128 128 bare

echo "$(stamp) ALL_DONE" > "$OUT/ALL_DONE"
echo "$(stamp) === $OWNER ALL_DONE ==="
