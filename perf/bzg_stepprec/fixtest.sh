#!/bin/bash
# l1024 fix test: candidate tree vs ship tree, SAME chip per pair, so digests compare within one card.
set -u
R=/home/ttuser/bzg/bzg-dit-stepprec; B=/home/ttuser/bzg; PY=$B/env/bin/python; DATA=$B/bzg-main-grade/spd-data
export TT_BIO_CACHE=$B/cache BOLTZ_CACHE=$B/cache
. $R/tt-bio/perf/bzg_precision/pod_lib.sh; CLAIM_N0=$(wc -l < $CLAIM)
FIX=$R/fix-tree; SHIP=$B/bzg-ship-cell/ship
O=$R/fixtest; mkdir -p $O
leg() { local name=$1 c=$2 tree=$3 inp=$4 smp=$5 out=$O/$1; mkdir -p $out
  [ -d $R/mcache/c$c ] || cp -a $B/census/metal-cache $R/mcache/c$c
  local try; for try in 1 2; do
  ( cd $tree && env PYTHONPATH=$tree TT_METAL_CACHE=$R/mcache/c$c TT_VISIBLE_DEVICES=$c \
     TT_BIO_LEASE_CARDS=$c TT_BIO_LEASE_HOLDER=worker:bzg-dit-stepprec OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
     timeout 2400 $PY perf/spd/bench.py --model boltz2 --data $DATA --out $out --chip $c --arm $name \
     --inputs $inp --warm 1 --seed 101 --samples $smp > $out/bench.log 2>&1 ); local rc=$?
  grep -q "active ethernet core" $out/bench.log || break
  rm -f $out/bench.jsonl; flock /tmp/bzg-reset.lock env PATH=$B/env/bin:$PATH timeout 300 tt-smi -r $c >> $out/reset.log 2>&1
  done
  echo "rc=$rc $(date -u +%FT%TZ)" > $out/status; }
watch_pod() { while [ ! -e $O/ALLDONE ]; do if f=$(foreign); then echo "FOREIGN $f"; touch $R/STOPPED-fixtest
  pkill -INT -f "out $O" ; sleep 20; pkill -9 -f "out $O"; return; fi; sleep 60; done; }
watch_pod & WP=$!
( leg ship_512b8 18 $SHIP 9TH6_512 8; leg fix_512b8 18 $FIX 9TH6_512 8 ) &
( leg ship_512b5 19 $SHIP 9TH6_512 5; leg fix_512b5 19 $FIX 9TH6_512 5 ) &
( leg ship_768b5 21 $SHIP 9W89 5; leg fix_768b5 21 $FIX 9W89 5 ) &
( leg ship_768b8 23 $SHIP 9W89 8; leg fix_768b8 23 $FIX 9W89 8 ) &
leg fix_1024b5 25 $FIX l1024 5 &
leg fix_1024b2 6 $FIX l1024 2 &
leg fix_1024b1 7 $FIX l1024 1 &
leg fix_1536b5 13 $FIX l1536 5 &
leg fix_1536b2 0 $FIX l1536 2 &
leg fix_256b5 1 $FIX l256 5 &
leg fix_2048b1 2 $FIX l2048 1 &
wait; touch $O/ALLDONE; kill $WP
for d in $O/*/; do grep '"ev": "rep"' $d/bench.jsonl | $PY -c "
import sys,json
for l in sys.stdin:
    r=json.loads(l); print('$(basename $d)', r['input'], r['kind'], r['digest'], r['finite'], r.get('fold_s'), (r.get('err') or '')[-90:].replace(chr(10),' '))"; done
