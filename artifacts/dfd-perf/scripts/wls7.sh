#!/bin/bash
# dfd-perf wls7: WORKLOAD-S on merged main 1ca3b23e9c (resident tile form, the Blackhole default), qb2 as the
# second box beside the Galaxy reading (dfd-land main_wls4, anx-glx chip 25). Seeds logged per dock call. It
# books its own window on a qb2 chip (owner worker:dfd-perf-stk), clock from sysfs every 5 s.
OUT=/home/ttuser/scratch/dfd/perf; card=${1:-3}; name=wls7; me=worker:dfd-perf-stk
TREE=/home/ttuser/.coworker/wt/dfd-perf/artifacts/dfd-perf/stack
PY=/home/ttuser/tt-bio-dev/env/bin/python; B=/home/ttuser/spd/feed/book.py
NOTE="dfd-perf WORKLOAD-S on main 1ca3b23e9c, resident tile, timing, one chip"
log() { echo "$name: $* $(date -u +%FT%TZ)" >> $OUT/$name.log; }
exec 9>$OUT/$name.runlock; flock -n 9 || exit 0
giveup=$(( $(date +%s) + 64800 ))
log "booking chip $card: $(python3 $B add $me $card 7800 --note "$NOTE")"
free() { flock -n /home/ttuser/spd_qb2_chip$card.lock true 2>/dev/null \
         && ! fuser -s /dev/tenstorrent/$card 2>/dev/null; }
while :; do
  python3 $B active $card | grep -qw $me && free && break
  [ $(date +%s) -ge $giveup ] && { log "no window, giving up"; python3 $B rm $me >/dev/null 2>&1; exit 0; }
  python3 $B list | grep -qw $me || python3 $B add $me $card 7800 --note "$NOTE" >/dev/null
  sleep 30
done
end=$(python3 $B list | awk -v me=$me "\$3==me{print \$2}")
exec 8>/home/ttuser/spd_qb2_chip$card.lock; flock -w 120 8 || { log "chip lock busy"; exit 0; }
( while :; do echo "$(date -u +%FT%TZ) $(cat "/sys/class/tenstorrent/tenstorrent!$card/tt_aiclk" 2>/dev/null) $(cut -d" " -f1 /proc/loadavg)" >> $OUT/$name.aiclk; sleep 5; done ) &
clk=$!
export TT_VISIBLE_DEVICES=$card TT_BIO_LEASE_CARDS=$card TT_BIO_LEASE_HOLDER=worker:dfd-perf
cd "$TREE" || exit 1
log "start chip $card head $(git rev-parse --short HEAD) window ends $end load $(cut -d" " -f1 /proc/loadavg)"
s=$(date +%s)
PYTHONPATH=$TREE timeout 7500 $PY /home/ttuser/scratch/dfd/workload_s5.py --edge-tp tile \
  --warmup-all --seeded --name $name >> $OUT/$name.log 2>&1; rc=$?
kill $clk 2>/dev/null
log "rc=$rc wall_s=$(( $(date +%s) - s ))"
log "aiclk during: $(cut -d" " -f2 $OUT/$name.aiclk | sort -n | uniq -c | tr "\n" " ")"
[ $rc -eq 124 ] && /home/ttuser/.local/bin/tt-smi -r $card >> $OUT/$name.log 2>&1
python3 $B rm $me >/dev/null 2>&1
