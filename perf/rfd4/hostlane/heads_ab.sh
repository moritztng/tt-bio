#!/bin/bash
# rfn-bh-heads paired A/B: main (A) against the branch (B, --overlap-writes) at the small G2 rungs, ABAB on one
# booked chip, the same seeds in every arm, so the design digests must match line for line.
#   heads_ab.sh A_TREE B_TREE OUT [CARDS] [ab|split]     detach it; logs to OUT/chain.log, ends with ALLDONE
# `split` runs only the branch tree at 256 b8l4, with and without --overlap-writes, to tell a crash of the branch
# from one of the box. `heads` runs only the branch tree at 128 b32, with and without --heads-on-card (H0/H1),
# so the CIFs of each seed can be compared and the rate read.
# Trees are `git archive` exports with a .sha file. Every leg runs inside its own started booking on a chip no
# one else has booked, under the box's benchlock, with --shared-box (a development line: ratios, not of record).
set -u
A=$(realpath "${1:?main tree}"); B=$(realpath "${2:?branch tree}"); OUT=$(realpath -m "${3:?out}"); CARDS=${4:-"3 0"}; MODE=${5:-ab}
PY=${PY:-$HOME/rfd4-fair/env/bin/python}; W=${W:-$HOME/rfd4-fair/bundle}; IN=${IN:-$HOME/rfd4-fair/inputs}
BOOK="python3 $HOME/spd/feed/book.py"; OWNER=${OWNER:-rfn-bh-heads}; BENCH=$HOME/.coworker/scripts/benchlock.sh
TSV=$HOME/spd/feed/windows.tsv; LOADMAX=${LOADMAX:-16}; BATCHES=${BATCHES:-3}; DEADLINE=$(( $(date +%s) + ${HOURS:-20} * 3600 ))
NOTE="rfn-bh-heads RFD4 paired A/B 128 b32 / 256 b8l4, main vs CIF writes overlapped, timing, one chip, one leg"
mkdir -p "$OUT"; exec >>"$OUT/chain.log" 2>&1
stamp() { echo "$(date -u +%FT%TZ) load $(cut -d' ' -f1 /proc/loadavg) $*"; }
mine() { awk -v o=$OWNER '$3 == o {print $1, $2, $4}' "$TSV" | tail -1; }
book() {  # the chip of CARDS that is free first
  local best= bs= c s e
  for c in $CARDS; do read -r s e < <($BOOK add $OWNER "$c" "$1" --note "$NOTE"); [[ ${s:-} =~ ^[0-9]+$ ]] || continue; [ -z "$bs" ] || [ "$s" -lt "$bs" ] && { bs=$s; best=$c; }; done
  $BOOK add $OWNER "$best" "$1" --note "$NOTE" >/dev/null
}
leg() {  # leg NAME TREE SIZE BATCH LANE [run.py args]
  # The window must cover the wait for the box's benchlock AND the leg's own 1000 s, or the leg starts
  # unbooked on a chip somebody else has since booked (Bov256-1, 19:00Z 11-30).
  local name=$1 tree=$2 size=$3 b=$4 lane=$5 need=1800 S E CARD now rc; shift 5
  while [ ! -e "$OUT/$name.done" ] && [ "$(date +%s)" -lt "$DEADLINE" ]; do
    read -r S E CARD < <(mine); now=$(date +%s)
    if [ -z "${S:-}" ] || [ $(( E - now )) -lt "$need" ]; then book $(( need + 120 )); read -r S E CARD < <(mine); stamp "$name booked chip $CARD $(date -u -d @"$S" +%H:%MZ)"; fi
    if [ "$S" -gt "$now" ]; then sleep $(( S - now < 60 ? S - now : 60 )); [ "$S" -gt "$(date +%s)" ] && book $(( need + 120 )); continue; fi
    if $BOOK active "$CARD" --except $OWNER >/dev/null; then stamp "$name waits, chip $CARD taken"; sleep 60; continue; fi
    ( flock -n 9 || exit 75
      export TT_VISIBLE_DEVICES=$CARD TT_BIO_LEASE_CARDS=$CARD TT_BIO_LEASE_HOLDER=worker:rfn-bh-heads
      export BENCHLOCK_MAXLOAD=$LOADMAX BENCHLOCK_LOAD_WAIT_S=60
      # wait for the box only as long as the booking still leaves room for the run itself
      export BENCHLOCK_WAIT_S=$(( E - $(date +%s) - 1050 ))
      [ "$BENCHLOCK_WAIT_S" -gt 0 ] || exit 75
      [ "$BENCHLOCK_WAIT_S" -gt 600 ] && export BENCHLOCK_WAIT_S=600
      cd "$tree" && PYTHONPATH=$tree "$BENCH" $OWNER -- timeout 1000 "$PY" perf/rfd4/fair/run.py --spec "$IN/pdl1-$size.yaml" \
        --weights "$W" --out "$OUT/$name" --part dev --shared-box --batch "$b" --lane-width "$lane" --batches "$BATCHES" \
        --max-attempts "$BATCHES" --max-foreign-cores 64 --quiet-timeout 0 --seed 2000 "$@" > "$OUT/$name.log" 2>&1 ) 9>"$HOME/spd_qb1_chip$CARD.lock"
    rc=$?; stamp "$name rc=$rc chip $CARD tree $(cat "$tree/.sha")"
    [ $rc = 75 ] && { sleep 60; continue; }
    touch "$OUT/$name.done"; $BOOK rm $OWNER
  done
}
stamp "pid $$ A $(cat "$A/.sha") B $(cat "$B/.sha") cards $CARDS"
for r in 1 2; do
  if [ "$MODE" = split ]; then
    leg Bsq256-$r "$B" 256 8 4
    leg Bov256-$r "$B" 256 8 4 --overlap-writes
    continue
  fi
  if [ "$MODE" = heads ]; then
    leg H0-128-$r "$B" 128 32 32
    leg H1-128-$r "$B" 128 32 32 --heads-on-card
    continue
  fi
  leg A128-$r "$A" 128 32 32
  leg B128-$r "$B" 128 32 32 --overlap-writes
  leg A256-$r "$A" 256 8 4
  leg B256-$r "$B" 256 8 4 --overlap-writes
done
$BOOK rm $OWNER
stamp ALLDONE
