#!/bin/bash
# rfn-bh-host window A: the card's unsynced wait on the host inside one RFD4 design on a booked qb2 chip.
# b1 at 128-512 with lever K paired in-process (--keep-ab), on one seed and reseeded, then the same stamps
# inside the gate rungs, then the reseeded cell on main's tt_bio.
#   window_a.sh TREE CARD OUT [SECONDS] [MAIN_TREE]     detach it; it books the chip, waits for the window, logs to OUT/chain.log
set -u
TREE=$(realpath "${1:?tree}"); CARD=${2:?card}; OUT=$(realpath -m "${3:?out}"); SECS=${4:-4500}; OLD=${5:-}
PY=${PY:-$HOME/scratch/shipflow/venv312-69dab5fb807c/bin/python}
W=${W:-$HOME/rfd4-bundle}; IN=${IN:-$HOME/rfn-census/inputs}; BOOK="python3 $HOME/spd/feed/book.py"; OWNER=rfn-bh-host
NOTE="rfn-bh-host RFD4 unsynced host-idle 128-512 + K paired + gate rung stamps, timing, one chip"
mkdir -p "$OUT"; exec >>"$OUT/chain.log" 2>&1
stamp() { echo "$(date -u +%FT%TZ) load $(cut -d' ' -f1 /proc/loadavg) $*"; }
stamp "pid $$ tree $(cat "$TREE/.sha") card $CARD"
while :; do   # re-adding pulls the window earlier when the work ahead ends early
  read -r S E < <($BOOK add $OWNER "$CARD" "$SECS" --note "$NOTE")
  now=$(date +%s); [ "$S" -le "$now" ] && break
  stamp "window $(date -u -d @"$S" +%H:%MZ)-$(date -u -d @"$E" +%H:%MZ)"; sleep $(( S - now < 60 ? S - now : 60 ))
done
exec 9>"$HOME/spd_qb2_chip$CARD.lock"; flock -w 1200 9 || { stamp "lock timeout"; $BOOK rm $OWNER; exit 1; }
export PYTHONPATH=$TREE TT_VISIBLE_DEVICES=$CARD TT_BIO_LEASE_CARDS=$CARD TT_BIO_LEASE_HOLDER=worker:rfn-bh-host
cd "$TREE"
left() { echo $(( E - $(date +%s) )); }
run() {  # run NAME NEED_S TIMEOUT_S SIZE ARGS...   (PP: the tree tt_bio is imported from, default TREE)
  local name=$1 need=$2 cap=$3 size=$4; shift 4
  [ "$(left)" -lt "$need" ] && { stamp "window short ($(left) s), skip $name"; return; }
  PYTHONPATH=${PP:-$TREE} timeout "$cap" "$PY" perf/rfd4/e2e/host_idle.py --spec "$IN/pdl1-$size.yaml" --weights "$W" \
    --out "$OUT/$name" --tag "$name" "$@" > "$OUT/$name.log" 2>&1
  stamp "$name rc=$? (tt_bio from $(cat "${PP:-$TREE}/.sha"))"
}
# 1. b1 on one seed, the WH-HOST cell: lead, gap and its pieces, write; K paired in-process
for s in 128 256 352 512; do run "idle$s" 300 600 "$s" --designs 4 --keep-ab 2; done
# 2. b1 with every design on its own seed, as served: the kept constant is another seed's
for s in 352 512; do run "reseed$s" 360 600 "$s" --designs 3 --keep-ab 3 --reseed; done
# 3. the gate rungs (fair/run.py: a batch a seed), 512 first
run gate512-b16l1 780 1200 512 --batch 16 --lane-width 1 --designs 2 --reseed
run gate256-b8l4 330 480 256 --batch 8 --lane-width 4 --designs 3 --keep-ab 1 --reseed
run gate128-b32 330 480 128 --batch 32 --designs 3 --keep-ab 1 --reseed
# 4. the same reseeded b1 cell with main's tt_bio (kept constant keyed on the whole batch)
[ -n "${OLD:-}" ] && for s in 512 352; do PP=$(realpath "$OLD") run "mainkey$s" 300 480 "$s" --designs 2 --keep-ab 2 --reseed; done
$BOOK rm $OWNER
stamp ALLDONE
