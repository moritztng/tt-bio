#!/usr/bin/env bash
set -euo pipefail
CHIP="${1:-3}"
DUR="${2:-1800}"
ROOT="/home/ttuser/scratch/rfn-bh-t1-v3"
TREE="$ROOT/tree"
OUT="$ROOT/out_s1_c${CHIP}"
PY="/home/ttuser/tt-bio-dev/env/bin/python"
LOCK="/home/ttuser/spd_qb2_chip${CHIP}.lock"
BOOK="/home/ttuser/spd/feed/book.py"

mkdir -p "$OUT"
rm -f "$OUT/ALL_DONE" "$OUT/run.exit"

echo "[$(date -u +%FT%TZ)] starting rfn-bh-t1-v3 Stage 1 on qb2:${CHIP} (dur=${DUR}s)"
export TT_VISIBLE_DEVICES="$CHIP"
export TT_BIO_LEASE_HOLDER="worker:rfn-bh-t1-v3"
export PYTHONPATH="$TREE"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4

if [ -f "$BOOK" ]; then
    python3 "$BOOK" reserve --who "rfn-bh-t1-v3-s1" --card "$CHIP" --duration "$DUR" --note "rfn-bh-t1-v3 stage1 base_sp2 tri_t1 screen" 2>&1 || true
fi

cleanup() {
    local rc=$?
    echo "$rc" > "$OUT/run.exit"
    if [ -f "$BOOK" ]; then
        python3 "$BOOK" release --who "rfn-bh-t1-v3-s1" --card "$CHIP" 2>&1 || true
    fi
    echo "[$(date -u +%FT%TZ)] finished rc=$rc"
}
trap cleanup EXIT

cd "$TREE"
flock -n "$LOCK" timeout -s INT -k 60 "$DUR" \
    "$PY" "$TREE/perf/rfd4/bh_t1_v3/screen_bh_t1_v3.py" \
    --legs in,out \
    --shapes 512x4,256x32,128x128 \
    --rounds 3 \
    --burst 4 \
    --out "$OUT/screen_v3.json"

touch "$OUT/ALL_DONE"
