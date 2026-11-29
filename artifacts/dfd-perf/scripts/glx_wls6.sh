#!/bin/bash
# dfd-perf gated WORKLOAD-S on anx-glx chip 25 (node 17) at the MERGE head f4b14772a, resident tile form,
# seeds logged per dock call (D-dfd-orch-131). Same protocol as glx_wls5, which read 19.056 s/complex at
# 0.46 % spread on 5ec195d28; this gives the gate reading on the sha dfd-land merges.
chip=25
node=17
OUT=$HOME/dfd/out
N=glx_wls6
T=$HOME/dfd/tt-bio-gate
[ -e $HOME/fleet/HANDBACK ] && exit 0
exec 9>$OUT/$N.runlock
flock -n 9 || exit 0
log() { echo "$N: $* $(date -u +%FT%TZ)" >> $OUT/$N.log; }
. $HOME/dfd/winwait.sh
winwait 900
if fuser -s /dev/tenstorrent/$node 2>/dev/null; then log "node $node busy, aborting"; exit 0; fi
load=$(cut -d' ' -f1 /proc/loadavg)
if [ "${load%%.*}" -ge 32 ]; then log "host load $load over the gate of 32, aborting"; exit 0; fi
export DFD_CKPT=$HOME/dfd/data/ckpt/extracted
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
export TT_VISIBLE_DEVICES=$chip TT_BIO_LEASE_CARDS=$chip TT_BIO_LEASE_HOLDER=worker:dfd-perf
PY=$HOME/fleet/env/bin/python
CLK=/sys/class/tenstorrent/tenstorrent\!$node/tt_aiclk
( while :; do echo "$(date -u +%FT%TZ) $(cat $CLK 2>/dev/null) $(cut -d' ' -f1 /proc/loadavg)"; sleep 5; done ) > $OUT/$N.aiclk 2>/dev/null &
clk=$!
trap 'kill $clk 2>/dev/null' EXIT
cd $T || exit 1
log "start chip $chip head $(git rev-parse --short HEAD) load $load"
s=$(date +%s)
PYTHONPATH=$T timeout 9000 $PY $HOME/dfd/workload_s6.py --edge-tp tile --warmup-all --seeded --name $N >> $OUT/$N.log 2>&1
rc=$?
kill $clk 2>/dev/null
log "rc=$rc wall_s=$(( $(date +%s) - s ))"
log "aiclk during: $(cut -d' ' -f2 $OUT/$N.aiclk | sort -n | uniq -c | tr '\n' ' ')"
log done
