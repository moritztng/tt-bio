#!/bin/bash
# Per-site device census of one RFD4 network call per size under the device profiler, on one booked QuietBox chip:
# glue/call_prof.sh (pair build, trunk entry, three passes by sublayer family, readback) and glue/gaps.py (card idle).
#   stage_b.sh TREE CARD OUT [SECONDS] [SIZES]      detach it; it books the chip, waits for the window, logs to OUT/chain.log
set -u
TREE=$(realpath "${1:?tree}"); CARD=${2:?card}; OUT=$(realpath -m "${3:?out}"); SECS=${4:-2700}; SIZES=${5:-128 256 352 512}
BOOK="python3 $HOME/spd/feed/book.py"; OWNER=rfn-census-prof
mkdir -p "$OUT"; exec >>"$OUT/chain.log" 2>&1
stamp() { echo "$(date -u +%FT%TZ) load $(cut -d' ' -f1 /proc/loadavg) $*"; }
stamp "pid $$ tree $(cat "$TREE/.sha") card $CARD"
while :; do
  read -r S E < <($BOOK add $OWNER "$CARD" "$SECS" --note "rfn-census RFD4 per-site device profile 128-512, one chip")
  now=$(date +%s); [ "$S" -le "$now" ] && break
  stamp "window $(date -u -d @"$S" +%H:%MZ)-$(date -u -d @"$E" +%H:%MZ)"; sleep $(( S - now < 60 ? S - now : 60 ))
done
exec 9>"$HOME/spd_qb2_chip$CARD.lock"; flock -w 1200 9 || { stamp "lock timeout"; $BOOK rm $OWNER; exit 1; }
export TT_BIO_LEASE_HOLDER=worker:rfn-census
for s in $SIZES; do
  [ $(( E - $(date +%s) )) -lt 420 ] && { stamp "window short, stop before $s"; break; }
  bash "$TREE/perf/rfd4/glue/call_prof.sh" "$OUT/call-$s" "$CARD" --n "$s" > "$OUT/call-$s.log" 2>&1
  stamp "call_prof $s rc=$?"
  python3 "$TREE/perf/rfd4/glue/gaps.py" "$OUT/call-$s" > "$OUT/call-$s/gaps.txt" 2>&1
done
$BOOK rm $OWNER
stamp ALLDONE
