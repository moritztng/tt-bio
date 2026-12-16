#!/bin/bash
set -u
ROW=/home/ttuser/bzg/bzg-dh2-grade
case "${1:-}" in
start)
  cd $ROW/tt-bio || exit 1
  export ROW TREE=$ROW/tt-bio DATA=$ROW/spd-data RUN=$ROW/run1 CHIPS="11 28" XCHECK=0
  export ARMS="n0 d2:L=+dit_hifi2+dit_cond_hifi2"
  export IN="9TH6,9W89,9W8A,9TY2,9W3L,9LV4,9LLG,28VJ,9HL2,9DBP,9PCQ,l512"
  mkdir -p $RUN
  setsid nohup bash perf/bzg_precision/grade_glx.sh > $ROW/run1.log 2>&1 &
  echo "grade pid $!"
  sleep 20
  RUN=$ROW/run1 setsid nohup bash perf/bzg_precision/pod_watch.sh >> $ROW/run1/watch.log 2>&1 &
  echo "watch pid $!"
  sleep 5; tail -8 $ROW/run1.log
  ;;
xprobe)
  # card independence: the d2 arm's first three inputs re-folded on chip 29, digests must equal chip 28's
  cd $ROW/tt-bio || exit 1
  out=$ROW/run1/x2/c29; mkdir -p $out
  mkdir -p $ROW/run1/mcache
  [ -d $ROW/run1/mcache/c29 ] || cp -a /home/ttuser/bzg/census/metal-cache $ROW/run1/mcache/c29 2>/dev/null || mkdir -p $ROW/run1/mcache/c29
  PYTHONPATH=$ROW/tt-bio TT_METAL_CACHE=$ROW/run1/mcache/c29 TT_VISIBLE_DEVICES=29 TT_BIO_LEASE_CARDS=29 \
    TT_BIO_LEASE_HOLDER=worker:bzg-dh2-grade setsid nohup timeout 10800 /home/ttuser/bzg/env/bin/python \
    perf/spd/bench.py --model boltz2 --data $ROW/spd-data --out $out --chip 29 \
    --arm "d2:L=+dit_hifi2+dit_cond_hifi2" --inputs ${XIN:-9TH6,9HL2,9DBP} --seed 101 --warm 0 \
    > $out/bench.log 2>&1 &
  echo "xprobe pid $!"
  ;;
esac
