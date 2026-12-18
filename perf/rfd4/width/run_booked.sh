#!/usr/bin/env bash
# Booking-aware launcher for qb1/qb2: reserves via book.py add, pulls START forward while waiting,
# acquires ~/spd_<box>_chip<card>.lock, runs the payload, and removes the booking on exit.
set -euo pipefail
BOX="$1"
CARD="$2"
OWNER="$3"
SECS="$4"
NOTE="$5"
shift 5
[ "${1:-}" = "--" ] && shift

BOOK="/home/ttuser/spd/feed/book.py"
LOCK="/home/ttuser/spd_${BOX}_chip${CARD}.lock"
stamp() { date -u +"%Y-%m-%dT%H:%M:%SZ"; }

cleanup() {
  local rc=$?
  echo "$(stamp) [run_booked] exiting rc=$rc; releasing booking $OWNER"
  python3 "$BOOK" rm "$OWNER" >/dev/null 2>&1 || true
  exit "$rc"
}
trap cleanup EXIT INT TERM

echo "$(stamp) [run_booked] owner=$OWNER box=$BOX card=$CARD secs=$SECS note=$NOTE"
while true; do
  read -r START END < <(python3 "$BOOK" add "$OWNER" "$CARD" "$SECS" --note "$NOTE")
  NOW=$(date +%s)
  if [ "$NOW" -ge "$START" ]; then
    echo "$(stamp) [run_booked] window live START=$START END=$END (now=$NOW), acquiring $LOCK"
    break
  fi
  WAIT=$((START - NOW))
  echo "$(stamp) [run_booked] waiting ${WAIT}s (START=$(date -u -d "@$START" +%FT%TZ 2>/dev/null || echo "$START"))"
  sleep $((WAIT < 30 ? WAIT : 30))
done

flock "$LOCK" "$@"
