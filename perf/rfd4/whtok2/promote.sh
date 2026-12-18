#!/bin/bash
# Move the next rfn-wh-token cell from pending/ into the pool queue when none of the row's
# cells is queued or running (spd-galaxy terms: at most one queued+running job total).
BOX=${BOX:-ubuntu@172.16.102.103}
timeout 60 ssh -o BatchMode=yes -o ConnectTimeout=10 "$BOX" '
  P=~/spd/pool; R=~/rfn/rfn-wh-token; mkdir -p "$R/pending" "$R/done"
  ls "$P/queue" 2>/dev/null | grep -q "^1-rfn-wh-token-" && exit 0
  for f in "$P/running"/*-1-rfn-wh-token-*.sh; do [ -e "$f" ] && [ ! -e "$f.end" ] && exit 0; done
  for f in "$R/pending"/1-rfn-wh-token-*.sh; do [ -e "$f" ] || exit 0
    c=$(basename "$f" .sh); c=${c#1-rfn-wh-token-}
    if [ -f "$R/out/$c/ok" ]; then mv "$f" "$R/done/$(basename "$f")"; continue; fi
    mv "$f" "$P/queue/" && echo "$(date -u +%FT%TZ) promoted $(basename "$f")" >> "$R/promote.log"; exit 0
  done'
