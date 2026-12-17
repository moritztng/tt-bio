#!/bin/bash
set -u
R=/home/ttuser/bzg/bzg-dit-stepprec; B=/home/ttuser/bzg; PY=$B/env/bin/python; DATA=$B/bzg-main-grade/spd-data
export TT_BIO_CACHE=$B/cache BOLTZ_CACHE=$B/cache
. $R/tt-bio/perf/bzg_precision/pod_lib.sh; CLAIM_N0=$(wc -l < $CLAIM)
P=$R/probe-tree; rm -rf $P; mkdir -p $P; cp -a $R/tt-bio/tt_bio $P/; cp -a $R/tt-bio/perf $P/
$PY /dev/stdin $R/tt-bio/tt_bio/tenstorrent.py $P/tt_bio/tenstorrent.py < $R/mkprobe.py || exit 1
O=$R/kvwprobe; mkdir -p $O
leg() { local name=$1 c=$2 inp=$3 smp=$4 out=$O/$1; mkdir -p $out
  [ -d $R/mcache/c$c ] || cp -a $B/census/metal-cache $R/mcache/c$c
  ( cd $P && env KVW_PROBE=1 TT_BIO_LEVERS=-diff_lanes-dit_act_l1 PYTHONPATH=$P TT_METAL_CACHE=$R/mcache/c$c TT_VISIBLE_DEVICES=$c \
     TT_BIO_LEASE_CARDS=$c TT_BIO_LEASE_HOLDER=worker:bzg-dit-stepprec OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
     timeout 2400 $PY perf/spd/bench.py --model boltz2 --data $DATA --out $out --chip $c --arm $name \
     --inputs $inp --warm 0 --seed 101 --samples $smp > $out/bench.log 2>&1 )
  echo "rc=$? $(date -u +%FT%TZ)" > $out/status; }
watch_pod() { while [ ! -e $O/ALLDONE ]; do if f=$(foreign); then echo "FOREIGN $f"; touch $R/STOPPED-probe
  pkill -INT -f "out $O" ; sleep 20; pkill -9 -f "out $O"; return; fi; sleep 60; done; }
watch_pod & WP=$!
leg s512b5 18 9TH6_512 5 & leg s512b8 19 9TH6_512 8 & leg l1024b1 21 l1024 1 &
leg l1024b5 23 l1024 5 & leg l1024b8 25 l1024 8 & leg l1536b1 6 l1536 1 & leg l1536b5 7 l1536 5 &
leg l768b8 13 9W89 8 &
wait; touch $O/ALLDONE; kill $WP
grep -h KVW_PROBE $O/*/bench.log | sort -u
