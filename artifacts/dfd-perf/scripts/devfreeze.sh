#!/bin/bash
# dfd-perf devfreeze: the host freeze sweep (hostfreeze.py) at the same seeds on a qb2 chip, tile
# form, head f4b14772a. Numerics, no timing. Books its own window, runs only inside it.
OUT=/home/ttuser/scratch/dfd/host; card=${1:-3}; name=devfreeze; me=worker:dfd-perf-frz
WT=/home/ttuser/.coworker/wt/dfd-perf; TREE=$WT/artifacts/dfd-perf/stack
PY=/home/ttuser/tt-bio-dev/env/bin/python; B=/home/ttuser/spd/feed/book.py
NOTE="dfd-perf frozen-sample sweep on a card at the host seeds, f4b14772a (numerics, no timing), one chip"
log() { echo "$name: $* $(date -u +%FT%TZ)" >> $OUT/$name.log; }
exec 9>$OUT/$name.runlock; flock -n 9 || exit 0
giveup=$(( $(date +%s) + 28800 ))
log "booking chip $card: $(python3 $B add $me $card 1500 --note "$NOTE")"
free() { flock -n /home/ttuser/spd_qb2_chip$card.lock true 2>/dev/null \
         && ! fuser -s /dev/tenstorrent/$card 2>/dev/null; }
while :; do
  python3 $B active $card | grep -qw $me && free && break
  [ $(date +%s) -ge $giveup ] && { log "no window, giving up"; python3 $B rm $me >/dev/null 2>&1; exit 0; }
  python3 $B list | grep -qw $me || python3 $B add $me $card 1500 --note "$NOTE" >/dev/null
  sleep 30
done
exec 8>/home/ttuser/spd_qb2_chip$card.lock; flock -w 120 8 || { log "chip lock busy"; exit 0; }
( while :; do echo "$(date -u +%FT%TZ) $(cat "/sys/class/tenstorrent/tenstorrent!$card/tt_aiclk" 2>/dev/null) $(cut -d" " -f1 /proc/loadavg)" >> $OUT/$name.aiclk; sleep 5; done ) &
clk=$!
export TT_VISIBLE_DEVICES=$card TT_BIO_LEASE_CARDS=$card TT_BIO_LEASE_HOLDER=worker:dfd-perf
cd "$TREE" || exit 1
log "start chip $card head $(git rev-parse --short HEAD) load $(cut -d" " -f1 /proc/loadavg)"
# 6ZK5_IMH first: it is the 2-in-30 ligand and the host has fewer poses of it
for leg in "6ZK5_IMH 100 40 660" "7AFX_R9K 0 20 660"; do
  set -- $leg
  PYTHONPATH=$TREE timeout $4 $PY $WT/artifacts/dfd-perf/scripts/hostfreeze.py --device tt --only $1 \
    --seed0 $2 --seeds $3 --unseeded 0 --dir $OUT/devfreeze --out $OUT/devfreeze_$1.json >> $OUT/$name.log 2>&1
  rc=$?; log "$1 rc=$rc"
  [ $rc -eq 124 ] && /home/ttuser/.local/bin/tt-smi -r $card >> $OUT/$name.log 2>&1
done
kill $clk 2>/dev/null
log "aiclk during: $(cut -d" " -f2 $OUT/$name.aiclk | sort -n | uniq -c | tr "\n" " ")"
python3 $B rm $me >/dev/null 2>&1
