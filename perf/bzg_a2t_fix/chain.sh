#!/bin/bash
# bzg-a2t-fix probe chain: split dit_sparse_a2t into its halves on 9LV4_512 (collapses) and 9HL2_512 (clean).
set -u
R=/home/ttuser/bzg/bzg-a2t-fix; PY=/home/ttuser/bzg/env/bin/python; G=/home/ttuser/bzg/bzg-main-grade
DATA=$G/spd-data; OUT=$R/probe
export TT_BIO_CACHE=/home/ttuser/bzg/cache BOLTZ_CACHE=/home/ttuser/bzg/cache
. $G/n0/perf/bzg_precision/pod_lib.sh
log() { echo "$(date -u +%FT%TZ) $*"; }
mkdir -p $OUT
run() {  # run <chip> <mode> <inputs>
  local c=$1 m=$2 in=$3 o=$OUT/$2-c$1
  mkdir -p $o
  [ -d $OUT/mcache/c$c ] || { mkdir -p $OUT/mcache; cp -a /home/ttuser/bzg/census/metal-cache $OUT/mcache/c$c 2>/dev/null || mkdir -p $OUT/mcache/c$c; }
  [ -e $OUT/STOPPED ] && return 3
  log "c$c start $m $in"
  ( cd $R/tree && A2T_PROBE=$m TT_BIO_LEVERS=+dit_sparse_a2t PYTHONPATH=$R/tree TT_METAL_CACHE=$OUT/mcache/c$c \
    TT_VISIBLE_DEVICES=$c TT_BIO_LEASE_CARDS=$c TT_BIO_LEASE_HOLDER=worker:bzg-a2t-fix timeout 3000 \
    $PY perf/bzg_a2t_fix/probe.py --model boltz2 --data $DATA --out $o --chip $c --arm "a2t$m:L=+dit_sparse_a2t" \
    --inputs $in --seed 101 --warm 0 > $o/bench.log 2>&1 )
  log "c$c rc=$? $m"
}
guard() { while sleep 600; do why=$(foreign) && { log "STOP: $why"; echo "$why" > $OUT/STOPPED
  pkill -INT -f "bzg_a2t_fix/probe.py"; sleep 30; pkill -KILL -f "bzg_a2t_fix/probe.py"; return; }; done; }
log "chain start"; guard & GP=$!
( run 0 check 28VJ_512,9DBP_512,9HL2_512,9LLG_512,9LV4_512,9PCQ_512 ) > $R/w_c0.log 2>&1 &
( run 2 check 9TH6_512,9TY2_512,9W3L_512,9W89_512,9W8A_512 ) > $R/w_c2.log 2>&1 &
wait $(jobs -p | grep -v "^$GP$"); kill $GP 2>/dev/null
log "CHAIN DONE"
