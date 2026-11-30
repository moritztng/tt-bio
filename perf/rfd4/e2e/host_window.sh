#!/bin/bash
# rfn-bh-host window: the card's unsynced wait on the host inside one RFD4 design on a booked qb1 / qb2 chip.
# b1 at 512-128 with lever K paired in-process (--keep-ab), on one seed and reseeded, the same stamps inside
# the gate rungs, then the reseeded 512 cell on an older tt_bio.
#   host_window.sh TREE CARDS OUT [MAIN_TREE]     detach it; logs to OUT/chain.log, ends with ALLDONE
# A leg is booked on its own (the earliest free chip of CARDS), and before it starts the chain rereads the
# arbiter and the host: it runs only inside its own started booking, with no booking of owner YIELD (env) active
# and load1 under LOADMAX, and holds the box's benchlock while it times. A leg that ran loaded is kept as
# NAME.loadedN and rerun, at most TRIES times. BOX (env, qb1 or qb2) names the chip locks. SET picks the legs.
set -u
TREE=$(realpath "${1:?tree}"); CARDS=${2:?cards, e.g. "1 0 2"}; OUT=$(realpath -m "${3:?out}"); OLD=${4:-}
PY=${PY:-$HOME/scratch/shipflow/venv312-69dab5fb807c/bin/python}
W=${W:-$HOME/rfd4-bundle}; IN=${IN:-$HOME/rfn-census/inputs}; BOOK="python3 $HOME/spd/feed/book.py"; OWNER=rfn-bh-host
SET=${SET:-cells}; YIELD=${YIELD:-}; BOX=${BOX:-qb2}; BENCH=$HOME/.coworker/scripts/benchlock.sh; TSV=$HOME/spd/feed/windows.tsv; LOADMAX=${LOADMAX:-16}; TRIES=${TRIES:-3}; THREADS=${THREADS:-1,2,4,8}; DEADLINE=$(( $(date +%s) + ${HOURS:-20} * 3600 ))
NOTE="rfn-bh-host RFD4 unsynced host-idle b1 + K paired + gate rung stamps, timing, one chip, one leg"
mkdir -p "$OUT"; exec >>"$OUT/chain.log" 2>&1
load() { cut -d' ' -f1 /proc/loadavg; }
stamp() { echo "$(date -u +%FT%TZ) load $(load) $*"; }
quiet() { awk -v m="$LOADMAX" '{exit !($1 < m)}' /proc/loadavg; }
mine() { awk -v o=$OWNER '$3 == o {print $1, $2, $4}' "$TSV" | tail -1; }
held() { [ -n "$YIELD" ] && awk -v n="$(date +%s)" -v y="$YIELD" '$3 == y && $1 <= n && n < $2 {f = 1} END {exit !f}' "$TSV"; }
book() {  # book NEED_S: the chip of CARDS that is free first
  local best= bs= c s e
  for c in $CARDS; do read -r s e < <($BOOK add $OWNER "$c" "$1" --note "$NOTE"); [[ ${s:-} =~ ^[0-9]+$ ]] || continue; [ -z "$bs" ] || [ "$s" -lt "$bs" ] && { bs=$s; best=$c; }; done
  $BOOK add $OWNER "$best" "$1" --note "$NOTE" >/dev/null
}
leg() {  # leg NAME NEED_S TIMEOUT_S SIZE ARGS...   (PP: the tree tt_bio is imported from, default TREE)
  local name=$1 need=$2 cap=$3 size=$4 try=0 S E CARD now rc l0; shift 4
  while [ ! -e "$OUT/$name.done" ] && [ "$(date +%s)" -lt "$DEADLINE" ]; do
    read -r S E CARD < <(mine); now=$(date +%s)
    if [ -z "${S:-}" ] || [ $(( E - now )) -lt "$need" ]; then book $(( need + 120 )); read -r S E CARD < <(mine); stamp "$name booked chip $CARD $(date -u -d @"$S" +%H:%MZ)-$(date -u -d @"$E" +%H:%MZ)"; fi
    if [ "$S" -gt "$now" ]; then sleep $(( S - now < 60 ? S - now : 60 )); [ "$S" -gt "$(date +%s)" ] && book $(( need + 120 )); continue; fi
    if held || $BOOK active "$CARD" --except $OWNER >/dev/null; then stamp "$name waits, chip $CARD or the host is taken"; sleep 60; continue; fi
    if ! quiet; then stamp "$name waits for load under $LOADMAX"; sleep 30; continue; fi
    l0=$(load)
    ( flock -n 9 || exit 75
      export TT_VISIBLE_DEVICES=$CARD TT_BIO_LEASE_CARDS=$CARD TT_BIO_LEASE_HOLDER=worker:rfn-bh-host
      export BENCHLOCK_MAXLOAD=$LOADMAX BENCHLOCK_WAIT_S=600 BENCHLOCK_LOAD_WAIT_S=60
      cd "$TREE" && PYTHONPATH=${PP:-$TREE} "$BENCH" $OWNER -- timeout "$cap" "$PY" perf/rfd4/e2e/host_idle.py --spec "$IN/pdl1-$size.yaml" \
        --weights "$W" --out "$OUT/$name" --tag "$name" "$@" > "$OUT/$name.log" 2>&1 ) 9>"$HOME/spd_${BOX}_chip$CARD.lock"
    rc=$?; try=$(( try + 1 )); stamp "$name rc=$rc try $try chip $CARD load at start $l0 (tt_bio from $(cat "${PP:-$TREE}/.sha"))"
    if [ $rc = 75 ]; then try=$(( try - 1 )); sleep 60; continue; fi
    if [ $rc = 0 ] && { quiet || [ $try -ge "$TRIES" ]; }; then quiet || stamp "$name kept loaded: a development line"; touch "$OUT/$name.done"
    else rm -rf "$OUT/$name.loaded$try"; mv "$OUT/$name" "$OUT/$name.loaded$try" 2>/dev/null; cp "$OUT/$name.log" "$OUT/$name.loaded$try.log"
      [ $try -ge "$TRIES" ] && [ $rc != 0 ] && { stamp "$name gave up"; touch "$OUT/$name.done"; }; fi
    $BOOK rm $OWNER
  done
}
stamp "pid $$ tree $(cat "$TREE/.sha") cards $CARDS"
if [ "$SET" = threads ]; then   # SET=threads: the host thread count, there and back in one process
  leg threads512 480 660 512 --designs 3 --threads-ab $THREADS
  leg threads352 360 600 352 --designs 3 --threads-ab $THREADS
elif [ "$SET" = record ]; then          # the cells of record: 10 kept designs a size, each on its own seed, then K paired
  leg rec512 660 900 512 --designs 11 --keep-ab 2 --reseed
  leg rec352 480 720 352 --designs 11 --keep-ab 2 --reseed
  leg threads512 480 660 512 --designs 3 --threads-ab $THREADS
  leg threads352 360 600 352 --designs 3 --threads-ab $THREADS
  leg gate512-b16l1 840 1200 512 --batch 16 --lane-width 1 --designs 2 --reseed
  leg gate256-b8l4 330 480 256 --batch 8 --lane-width 4 --designs 3 --keep-ab 1 --reseed
  leg gate128-b32 330 480 128 --batch 32 --designs 3 --keep-ab 1 --reseed
  leg idle256 240 480 256 --designs 4 --keep-ab 2 --reseed
  leg idle128 240 480 128 --designs 4 --keep-ab 2 --reseed
else
  leg idle512 420 600 512 --designs 4 --keep-ab 2                 # b1 on one seed, the WH-HOST cell
  leg reseed512 420 600 512 --designs 3 --keep-ab 3 --reseed       # every design on its own seed, as served
  leg idle352 300 600 352 --designs 4 --keep-ab 2
  leg reseed352 300 600 352 --designs 3 --keep-ab 3 --reseed
  leg gate512-b16l1 840 1200 512 --batch 16 --lane-width 1 --designs 2 --reseed   # the gate rungs: a batch a seed
  leg idle256 240 480 256 --designs 4 --keep-ab 2
  leg idle128 240 480 128 --designs 4 --keep-ab 2
  leg gate256-b8l4 330 480 256 --batch 8 --lane-width 4 --designs 3 --keep-ab 1 --reseed
  leg gate128-b32 330 480 128 --batch 32 --designs 3 --keep-ab 1 --reseed
  [ -n "$OLD" ] && PP=$(realpath "$OLD") leg mainkey512 360 480 512 --designs 2 --keep-ab 2 --reseed   # kept constant keyed on the whole batch
fi
$BOOK rm $OWNER
stamp ALLDONE
