#!/usr/bin/env bash
set -euo pipefail
CARD="${1:-1}"
BASE_DIR="/home/ttuser/scratch/rfn-bh-t1-sweep"
ROOT="$BASE_DIR/tree"
OUT="$BASE_DIR/out_s1_c${CARD}"
PY="/home/ttuser/tt-bio-dev/env/bin/python"
OWNER="rfn-bh-t1-sweep-s1"
BOOK="/home/ttuser/spd/feed/book.py"

export PATH="$HOME/.local/bin:/home/ttuser/.tenstorrent-venv/bin:/home/ttuser/tt-bio-dev/env/bin:$PATH"
export TT_VISIBLE_DEVICES="$CARD"
export TT_BIO_LEASE_CARDS="$CARD"
export TT_BIO_LEASE_HOLDER="worker:${OWNER}-qb2"
export PYTHONPATH="$ROOT"
export TT_METAL_WATCHER_DISABLE=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export TT_BIO_LEASE_TIMEOUT=900

cleanup() {
  python3 "$BOOK" rm "$OWNER" >/dev/null 2>&1 || true
}
trap cleanup EXIT
stamp() { date -u +"%Y-%m-%dT%H:%M:%SZ"; }

read -r BSTART BEND < <(python3 "$BOOK" add "$OWNER" "$CARD" 1500 --note "rfn-bh-t1-sweep stage1 micro-screen+ABL+PROF")
echo "$(stamp) booked card=$CARD window=${BSTART}..${BEND}"
while true; do
  ACTIVE="$(python3 "$BOOK" active "$CARD" --except "$OWNER" 2>/dev/null || true)"
  NOW="$(date +%s)"
  BUSY="$(lsof -t "/dev/tenstorrent/${CARD}" 2>/dev/null | wc -l || true)"
  BUSY="${BUSY//[^0-9]/}"
  BUSY="${BUSY:-0}"
  if [ "$NOW" -ge "$BSTART" ] && [ -z "$ACTIVE" ] && [ "$BUSY" -eq 0 ]; then
    echo "$(stamp) card $CARD free, starting stage1 screen"
    break
  fi
  if [ "$NOW" -ge "$BEND" ]; then
    read -r BSTART BEND < <(python3 "$BOOK" add "$OWNER" "$CARD" 1500 --note "rfn-bh-t1-sweep stage1 micro-screen+ABL+PROF")
    echo "$(stamp) renewed booking window=${BSTART}..${BEND}"
  elif [ "$NOW" -lt "$BSTART" ]; then
    # Re-run add to pull forward if the ahead job finishes early (never slides later).
    read -r BSTART BEND < <(python3 "$BOOK" add "$OWNER" "$CARD" 1500 --note "rfn-bh-t1-sweep stage1 micro-screen+ABL+PROF")
  fi
  echo "$(stamp) waiting card=$CARD active=${ACTIVE:-none} busy=$BUSY start=$BSTART now=$NOW"
  sleep 20
done

mkdir -p "$OUT"
cd "$ROOT"
timeout 1200 "$PY" "$ROOT/perf/rfd4/bh_t1_sweep/screen_bh_t1.py" \
  --shapes 512x4,256x32,128x128 \
  --abl-shapes 512x4 \
  --rounds 4 --burst 4 \
  --out "$OUT/screen_s1.json"
echo "$(stamp) ALL_DONE rc=0"
touch "$OUT/ALL_DONE"
