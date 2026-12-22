#!/usr/bin/env bash
# rfn-bh-t2-v3 Stage 1 standalone tri_t2pk screen on qb2 (Blackhole p300c-dev).
# Avoids qb2:2 (rfn-bh-t1-lut2z-c4-retime) and qb2:3 (cardblock-qb2-3).
set -euo pipefail

CARD="${1:-0}"
OWNER="${OWNER:-rfn-bh-t2-v3-s1}"
SUITE="${SUITE:-s1}"
WAIT_SECS="${WAIT_SECS:-1700}"
BASE_DIR="/home/ttuser/scratch/rfn-bh-t2-v3"
ROOT="${ROOT:-$BASE_DIR/tree}"
OUT="${OUT:-$BASE_DIR/screen_c${CARD}_v3}"
PY="${PY:-/home/ttuser/tt-bio-dev/env/bin/python}"
BOOK_PY="/home/ttuser/spd/feed/book.py"

mkdir -p "$OUT"
export PATH="$HOME/.local/bin:/home/ttuser/.tenstorrent-venv/bin:/home/ttuser/tt-bio-dev/env/bin:$PATH"
export TT_VISIBLE_DEVICES="$CARD"
export TT_BIO_LEASE_CARDS="$CARD"
export TT_BIO_LEASE_HOLDER="worker:${OWNER}-qb2"
export PYTHONPATH="$ROOT"
export TT_METAL_WATCHER_DISABLE=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export TT_BIO_LEASE_TIMEOUT="${TT_BIO_LEASE_TIMEOUT:-900}"
unset TT_BIO_LEVERS

stamp() { date -u +"%Y-%m-%dT%H:%M:%SZ"; }
win_bounds() {
  awk -v o="$OWNER" '$3==o {print $1, $2; exit}' /home/ttuser/spd/feed/windows.tsv 2>/dev/null || true
}

while true; do
  read -r START END < <(win_bounds || echo "0 0")
  if [ "${END:-0}" -eq 0 ]; then
    echo "$(stamp) ERROR: no booking for $OWNER in windows.tsv" >&2
    exit 1
  fi
  NOW="$(date +%s)"
  if [ "$NOW" -ge "$(( END - 90 ))" ]; then
    echo "$(stamp) ERROR: booking nearly ended (now=$NOW end=$END)" >&2
    exit 1
  fi
  if [ "$NOW" -ge "$START" ]; then
    holder="$(python3 "$BOOK_PY" active "$CARD" --except "$OWNER" 2>/dev/null || echo "")"
    if [ -z "$holder" ]; then
      LOCK="/home/ttuser/spd_qb2_chip${CARD}.lock"
      exec 9>"$LOCK"
      if flock -n 9; then
        echo "$(stamp) acquired booking + flock card=$CARD window=${START}..${END}"
        break
      fi
      exec 9>&-
    else
      echo "$(stamp) waiting: card=$CARD active=$holder"
    fi
  else
    python3 "$BOOK_PY" add "$OWNER" "$CARD" "$WAIT_SECS" --note "rfn-bh-t2-v3 Stage 1 $SUITE screen" >/dev/null 2>&1 || true
    echo "$(stamp) waiting $(( START - NOW ))s for booking start ($START..$END)"
  fi
  sleep 20
done

cleanup() {
  local rc=$?
  echo "$(stamp) === $OWNER exit rc=$rc; releasing booking $OWNER ==="
  python3 "$BOOK_PY" rm "$OWNER" >/dev/null 2>&1 || true
}
trap cleanup EXIT

SHAPES="${SHAPES:-512x4 256x32 128x128}"
REPS="${REPS:-8}"
ROUNDS="${ROUNDS:-2}"
for sh in $SHAPES; do
  if [ -f "$OUT/screen_${sh}.done" ]; then
    echo "$(stamp) [skip done] $sh"
    continue
  fi
  rm -f "$OUT/screen_${sh}.jsonl"
  echo "$(stamp) [screen] $sh start"
  timeout -s INT -k 30 900 "$PY" "$ROOT/perf/rfd4/bh_t2_v3/screen_bh_t2_v3.py" \
    --shape "$sh" --suite "$SUITE" --reps "$REPS" --rounds "$ROUNDS" --out "$OUT/screen_${sh}.jsonl"
  touch "$OUT/screen_${sh}.done"
  echo "$(stamp) [screen] $sh done"
done

touch "$OUT/ALL_DONE"
echo "$(stamp) === $OWNER ALL_DONE ==="
