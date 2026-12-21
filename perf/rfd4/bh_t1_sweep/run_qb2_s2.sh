#!/usr/bin/env bash
set -euo pipefail

CARD="${1:-1}"
OWNER="rfn-bh-t1-sweep-s2"
BOOK="/home/ttuser/spd/feed/book.py"
ROOT="/home/ttuser/scratch/rfn-bh-t1-sweep"
TREE="$ROOT/tree"
OUT="$ROOT/out_s2_c${CARD}/screen_s2.json"
EXITF="$ROOT/run_s2_c${CARD}.exit"
PY="/home/ttuser/tt-bio-dev/env/bin/python"

rm -f "$EXITF"
mkdir -p "$(dirname "$OUT")"

# Wait until our booking on CARD is active and /dev/tenstorrent/$CARD has no open holders.
# Poll every 2s when within 90s of start so we do not miss the slot handoff.
for ((i = 0; i < 1200; i++)); do
    NOW=$(date +%s)
    WIN=$(python3 "$BOOK" add "$OWNER" "$CARD" 1200 --note "rfn-bh-t1-sweep stage2 gath_cpu + c4 iso + out (no zp3)" 2>/dev/null || true)
    START=$(echo "$WIN" | awk '{print $1}')
    ACTIVE=$(python3 "$BOOK" active "$CARD" --except "$OWNER" 2>/dev/null || true)
    BUSY=$(fuser "/dev/tenstorrent/${CARD}" 2>/dev/null | tr ' ' '\n' | grep -cE '^[0-9]+$' || true)
    BUSY=${BUSY:-0}
    if [[ -n "$START" && "$NOW" -ge "$START" && -z "$ACTIVE" && "$BUSY" -eq 0 ]]; then
        echo "$(date -u +%FT%TZ) card=$CARD booked+free (window=$WIN), launching stage2"
        break
    fi
    if ((i % 10 == 0)); then
        echo "$(date -u +%FT%TZ) waiting card=$CARD now=$NOW start=${START:-?} active=${ACTIVE:-none} busy=$BUSY"
    fi
    if [[ -n "$START" && $((START - NOW)) -le 90 ]]; then
        sleep 2
    else
        sleep 15
    fi
done

ACTIVE=$(python3 "$BOOK" active "$CARD" --except "$OWNER" 2>/dev/null || true)
BUSY=$(fuser "/dev/tenstorrent/${CARD}" 2>/dev/null | tr ' ' '\n' | grep -cE '^[0-9]+$' || true)
BUSY=${BUSY:-0}
if [[ -n "$ACTIVE" || "$BUSY" -ne 0 ]]; then
    echo "$(date -u +%FT%TZ) ABORT card=$CARD active=${ACTIVE:-none} busy=$BUSY"
    echo "99" > "$EXITF"
    exit 99
fi

cd "$TREE"
set +e
TT_VISIBLE_DEVICES="$CARD" timeout 900 "$PY" perf/rfd4/bh_t1_sweep/screen_bh_t1_s2.py \
    --shapes 512x4,256x32,128x128 --rounds 3 --burst 4 --legs in,out --out "$OUT"
RC=$?
set -e

python3 "$BOOK" rm "$OWNER" >/dev/null 2>&1 || true
echo "$RC" > "$EXITF"
echo "$(date -u +%FT%TZ) ALL_DONE rc=$RC out=$OUT"
exit "$RC"
