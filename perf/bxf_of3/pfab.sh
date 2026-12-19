#!/bin/bash
# bxf-of3: prefetch smoke + rough A/B of the width-1 rate cell, qb2 card 3 (clock-guard card: functional check,
# numbers are rough, AICLK recorded). serial = wk/bxf-of3 tree, pf = wk/bxf-of3-prefetch tree. ABBA.
A=/home/ttuser/.coworker/wt/bxf-of3
B=/home/ttuser/.coworker/wt/bxf-of3-pf
O=$A/artifacts/bxf-of3/pfab
PY=/home/ttuser/tt-bio-dev/env/bin/python3
mkdir -p $O
export TT_VISIBLE_DEVICES=3 TT_BIO_LEASE_CARDS=3 TT_BIO_LEASE_HOLDER=worker:bxf-of3
IN=9TH6_512,9W89_512,9W8A_512,9TY2_512,9W3L_512,9LV4_512
run() { echo "$(date -u +%FT%TZ) start $1" >> $O/run.log
  cd $2 && PYTHONPATH=$2 timeout 1200 $PY $A/perf/bxf_of3/rate.py --tree $2 --inputs $IN --fast --passes 2 \
     --out $O/$1.json > $O/$1.log 2>&1
  rc=$?; echo "$(date -u +%FT%TZ) end $1 rc=$rc $(grep RATE $O/$1.log | tail -1)" >> $O/run.log; }
run pf1 $B
run serial1 $A
run serial2 $A
run pf2 $B
echo "$(date -u +%FT%TZ) ALL DONE" >> $O/run.log
