#!/bin/bash
# Wait for a card to have no holder (a sibling row's job is finishing on it), then run the arms.
# usage: wait_run.sh <card> <grant> <max_wait_s> <arm> [<arm> ...]
set -u
OUT=/home/ttuser/.coworker/wt/bxf-of3/artifacts/bxf-of3/ab1
CARD=$1; GRANT=$2; MAXW=$3; shift 3
t0=$(date +%s)
while :; do
  busy=""
  for p in $(ls /proc | grep -E '^[0-9]+$'); do
    if ls -l /proc/$p/fd 2>/dev/null | grep -q "tenstorrent/$CARD\$"; then busy="$p"; break; fi
  done
  [ -z "$busy" ] && break
  if [ $(( $(date +%s) - t0 )) -ge "$MAXW" ]; then
    echo "GAVE UP waiting for card $CARD, still held by pid $busy $(date -u +%FT%TZ)" >> "$OUT/card$CARD.log"
    exit 1
  fi
  sleep 60
done
echo "card $CARD free after $(( $(date +%s) - t0 ))s $(date -u +%FT%TZ)" >> "$OUT/card$CARD.log"
exec "$OUT/run.sh" "$CARD" "$GRANT" "$@"
