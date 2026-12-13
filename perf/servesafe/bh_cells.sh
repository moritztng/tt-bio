#!/bin/bash
# bh_cells.sh TREE CARD OUT [SECONDS]   the device-timeout cells on one booked QuietBox chip (Blackhole), detached.
# Books CARD through the box's book.py, waits for the window, then on a cold kernel cache each runs with
# TT_METAL_OPERATION_TIMEOUT_SECONDS=2: RFD4 512 b1 as served (eager trunk) and with +trunk_trace (four designs, so
# every recycle depth captures and replays), Boltz-2 1024, Protenix-v2 1024, ESMFold-2 1024. CELLS names a subset. A cell that prints "TIMEOUT: device" is run again at 8 s, then at 30 s.
# rc 0 with no such line means no device wait went that long without dispatch progress. OUT/summary.tsv has one
# line a cell: name, timeout, rc, timeout lines, wall, AICLK median/min/max of the node the cell opened, host load,
# trace captures taken and refused (RFD4's trunk replays only what it captured).
# The chain gives up at GIVEUP (epoch) if its window never starts. A fire can leave the chip wanting a reset; the
# chain does not reset it: a cell that then fails without a timeout line stops the chain with CHIP-NEEDS-RECOVERY.
set -u
TREE=$(realpath "${1:?tree}"); CARD=${2:?card}; OUT=$(realpath -m "${3:?out}"); SECS=${4:-3600}
PY=${PY:-$HOME/scratch/shipflow/venv312-69dab5fb807c/bin/python}
W=${W:-$HOME/rfd4-bundle}; IN=${IN:-$HOME/rfn-census/inputs}; BOOK="python3 $HOME/spd/feed/book.py"; OWNER=rfn-servesafe2
GIVEUP=${GIVEUP:-$(date -u -d '2026-12-01 12:00' +%s)}
NOTE="rfn-servesafe2 device-timeout cells at 2 s, cold cache: RFD4 512 traced, Boltz-2 / Protenix-v2 / ESMFold-2 1024, one chip, no timing claim"
mkdir -p "$OUT"; exec >>"$OUT/chain.log" 2>&1
stamp() { echo "$(date -u +%FT%TZ) load $(cut -d' ' -f1 /proc/loadavg) $*"; }
stamp "pid $$ tree $(cat "$TREE/.sha") card $CARD"
while :; do   # re-adding pulls the window earlier when the work ahead ends early
  read -r S E < <($BOOK add $OWNER "$CARD" "$SECS" --note "$NOTE")
  now=$(date +%s); [ "${S:-0}" -gt 0 ] && [ "$S" -le "$now" ] && break
  [ "$now" -gt "$GIVEUP" ] && { stamp "no window by the give-up time"; $BOOK list; $BOOK rm $OWNER; exit 3; }
  [ "${S:-0}" -gt 0 ] && stamp "window $(date -u -d @"$S" +%H:%MZ)-$(date -u -d @"$E" +%H:%MZ)" || stamp "book.py gave no window"
  d=$(( ${S:-0} - now )); sleep $(( d > 0 && d < 60 ? d : 60 ))
done
exec 9>"$HOME/spd_qb2_chip$CARD.lock"; flock -w 1200 9 || { stamp "lock timeout"; $BOOK rm $OWNER; exit 1; }
export PYTHONPATH=$TREE TT_VISIBLE_DEVICES=$CARD TT_BIO_LEASE_CARDS=$CARD TT_BIO_LEASE_HOLDER=worker:rfn-servesafe2
cd "$TREE"
left() { echo $(( E - $(date +%s) )); }
cell() {  # cell NAME TIMEOUT_S CAP_S CMD...   -> 0 clean, 1 fired, 2 failed otherwise, 3 skipped
  local name=$1 tmo=$2 cap=$3 o=$OUT/$1-t$2; shift 3
  [ "$(left)" -lt 120 ] && { stamp "window short ($(left) s), skip $name t$tmo"; return 3; }
  [ "$(left)" -lt "$cap" ] && cap=$(left)
  mkdir -p "$o"; local t0=$(date +%s)
  O=$o TT_METAL_OPERATION_TIMEOUT_SECONDS=$tmo TT_METAL_CACHE=$o/jit timeout -k 30 "$cap" "$@" > "$o/harness.log" 2>&1 & local P=$!
  ( while kill -0 $P 2>/dev/null; do
      for p in $P $(pgrep -P $P); do
        for n in $(ls -l /proc/$p/fd 2>/dev/null | grep -o 'tenstorrent/[0-9]*' | cut -d/ -f2 | sort -u); do
          echo "$(date +%s) $n $(cat "/sys/class/tenstorrent/tenstorrent!$n/tt_aiclk" 2>/dev/null) $(cut -d' ' -f1 /proc/loadavg)"
        done
      done; sleep 1
    done ) > "$o/aiclk.tsv" & local S=$!
  wait $P; local rc=$?; kill $S 2>/dev/null; rm -rf "$o/jit"
  local fired=$(grep -c 'TIMEOUT: device' "$o/harness.log")
  local clk=$(awk '$3>0{print $3}' "$o/aiclk.tsv" | sort -n | awk '{a[NR]=$1} END{if(NR) print a[int((NR+1)/2)]"/"a[1]"/"a[NR]; else print "none"}')
  printf '%s\t%s\trc=%s\ttimeouts=%s\twall=%ss\taiclk_med/min/max=%s\tload=%s\ttrace_captured/refused=%s/%s\n' "$name" "$tmo" \
    "$rc" "$fired" "$(( $(date +%s) - t0 ))" "$clk" "$(cut -d' ' -f1 /proc/loadavg)" \
    "$(grep -c '\[trace\].*captured' "$o/harness.log")" "$(grep -c '\[trace\].*refused' "$o/harness.log")" >> "$OUT/summary.tsv"
  stamp "$name t$tmo rc=$rc timeouts=$fired aiclk $clk"
  [ "$fired" -gt 0 ] && return 1; [ "$rc" = 0 ] && return 0; return 2
}
ladder() {  # ladder NAME CAP_S CMD...   2 s, then 8 and 30 s only while the cell fires
  local name=$1 cap=$2 tmo; shift 2
  for tmo in 2 8 30; do
    cell "$name" "$tmo" "$cap" "$@"; case $? in
      0|3) return 0;;
      2) [ "$tmo" != 2 ] && { stamp "CHIP-NEEDS-RECOVERY: $name did not run after its fire, chain stops"; $BOOK rm $OWNER; exit 4; }
         return 2;;
    esac
  done
}
fold() { exec "$PY" perf/of3_4xpd/xmodel_ab.py --model "$1" --tree "$TREE" --size 1024 --repeat 1 --label "bh-$1" --out "$O/result.json"; }
rfd4() { exec "$PY" perf/rfd4/e2e/host_idle.py --spec "$IN/pdl1-512.yaml" --weights "$W" --out "$O/rows" --tag rfd4-512 --designs 3; }
rfd4t() { TT_BIO_LEVERS=+trunk_trace exec "$PY" perf/rfd4/e2e/host_idle.py --spec "$IN/pdl1-512.yaml" --weights "$W" --out "$O/rows" --tag rfd4-512-traced --designs 4; }
export -f fold rfd4 rfd4t; export PY TREE IN W
for c in ${CELLS:-rfd4-512b1 rfd4-512b1-traced boltz2-1024 protenix-v2-1024 esmfold2-1024}; do case $c in
  rfd4-512b1) ladder $c 600 bash -c rfd4;;
  rfd4-512b1-traced) ladder $c 700 bash -c rfd4t;;
  boltz2-1024) ladder $c 900 bash -c 'fold boltz2';;
  protenix-v2-1024) ladder $c 1500 bash -c 'fold protenix-v2';;
  esmfold2-1024) ladder $c 1200 bash -c 'fold esmfold2';;
esac; done
$BOOK rm $OWNER
stamp ALLDONE
