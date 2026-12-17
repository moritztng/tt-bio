#!/bin/bash
# l1024 crash bisect: which tree / lever set reproduces the _atom_kvw L1 CB clash. Cold fold only, one chip a leg.
set -u
R=/home/ttuser/bzg/bzg-dit-stepprec
B=/home/ttuser/bzg
PY=$B/env/bin/python
DATA=$B/bzg-main-grade/spd-data
SEED_CACHE=$B/census/metal-cache
export TT_BIO_CACHE=$B/cache BOLTZ_CACHE=$B/cache
. $R/tt-bio/perf/bzg_precision/pod_lib.sh
CLAIM_N0=$(wc -l < $CLAIM)
O=$R/bisect1024; mkdir -p $O
log() { echo "$(date -u +%FT%TZ) $*"; }
leg() {  # name chip tree levers
  local name=$1 c=$2 tree=$3 lv=$4 out=$O/$1
  mkdir -p $out
  [ -d $R/mcache/c$c ] || cp -a $SEED_CACHE $R/mcache/c$c 2>/dev/null || mkdir -p $R/mcache/c$c
  local try rc=1
  for try in 1 2; do
    ( cd $tree && env ${lv:+TT_BIO_LEVERS=$lv} PYTHONPATH=$tree TT_METAL_CACHE=$R/mcache/c$c \
        TT_VISIBLE_DEVICES=$c TT_BIO_LEASE_CARDS=$c TT_BIO_LEASE_HOLDER=worker:bzg-dit-stepprec \
        OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
        timeout 2400 $PY perf/spd/bench.py --model boltz2 --data $DATA --out $out --chip $c \
        --arm $name --inputs l1024 --warm 0 --seed 101 > $out/bench.log 2>&1 )
    rc=$?
    grep -q "active ethernet core" $out/bench.log || break
    rm -f $out/bench.jsonl
    flock /tmp/bzg-reset.lock env PATH=$B/env/bin:$PATH timeout 300 tt-smi -r $c >> $out/reset.log 2>&1
  done
  local res=$(grep -c '"finite": true' $out/bench.jsonl 2>/dev/null) clash=$(grep -c 'clash with L1' $out/bench.jsonl 2>/dev/null)
  echo "rc=$rc finite=$res clash=$clash $(date -u +%FT%TZ)" > $out/status
  log "$name chip $c rc=$rc finite=$res clash=$clash"
}
watch_pod() {
  while [ ! -e $O/ALLDONE ]; do
    if f=$(foreign); then log "FOREIGN: $f -- stopping"; touch $R/STOPPED-bisect1024
      pkill -INT -f "bench.py --model boltz2 --data $DATA --out $O" || true; sleep 20
      pkill -9 -f "bench.py --model boltz2 --data $DATA --out $O" || true; return; fi
    sleep 60
  done
}
log "bisect start"
watch_pod & WP=$!
leg ship_def   18 $B/bzg-ship-cell/ship "" &
leg ditfuse_def 19 $B/bzg-dit-fuse/tt-bio "" &
leg ship_noactl1 21 $B/bzg-ship-cell/ship "-dit_act_l1" &
leg m77_def    23 $B/bzg-census-main77/tt-bio "" &
leg br_def     25 $R/tt-bio "" &
wait
touch $O/ALLDONE; kill $WP 2>/dev/null
log "bisect done"; cat $O/*/status
