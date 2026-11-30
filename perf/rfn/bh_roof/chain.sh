#!/bin/bash
# roof.py on one booked QuietBox chip: books the chip, waits for the window, holds the chip flock, runs to the window's end.
#   chain.sh TREE CARD OUT [SECONDS] [roof.py args...]      detach it; logs to OUT/chain.log. A rerun resumes the grid.
set -u
TREE=$(realpath "${1:?tree}"); CARD=${2:?card}; OUT=$(realpath -m "${3:?out}"); SECS=${4:-4200}; shift 4 || shift $#
PY=${PY:-$HOME/scratch/shipflow/venv312-69dab5fb807c/bin/python}
W=${W:-$HOME/rfd4-bundle}; BOOK="python3 $HOME/spd/feed/book.py"; OWNER=rfn-bh-roof
mkdir -p "$OUT"; exec >>"$OUT/chain.log" 2>&1
stamp() { echo "$(date -u +%FT%TZ) load $(cut -d' ' -f1 /proc/loadavg) $*"; }
stamp "pid $$ tree $(cat "$TREE/.sha") card $CARD"
while :; do   # re-adding pulls the window earlier when the work ahead ends early
  read -r S E < <($BOOK add $OWNER "$CARD" "$SECS" --note "rfn-bh-roof matmul roof by format and fidelity, timing, one chip")
  now=$(date +%s); [ "$S" -le "$now" ] && break
  stamp "window $(date -u -d @"$S" +%H:%MZ)-$(date -u -d @"$E" +%H:%MZ)"; sleep $(( S - now < 60 ? S - now : 60 ))
done
exec 9>"$HOME/spd_qb2_chip$CARD.lock"; flock -w 1200 9 || { stamp "lock timeout"; $BOOK rm $OWNER; exit 1; }
export PYTHONPATH=$TREE TT_VISIBLE_DEVICES=$CARD TT_BIO_LEASE_CARDS=$CARD TT_BIO_LEASE_HOLDER=worker:rfn-bh-roof TREE_SHA=$(cat "$TREE/.sha")
cd "$TREE"
left=$(( E - $(date +%s) ))
stamp "start, $left s left"
timeout $(( left - 30 )) "$PY" perf/rfn/bh_roof/roof.py --weights "$W" --out "$OUT" --deadline $(( E - 120 )) "$@" > "$OUT/roof.$(date +%s).log" 2>&1
stamp "roof rc=$?"
$BOOK rm $OWNER
stamp ALLDONE
