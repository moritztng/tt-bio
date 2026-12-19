#!/bin/bash
cd /home/ttuser/.coworker/wt/bxf-of3
while kill -0 46336 2>/dev/null; do sleep 10; done
O=artifacts/bxf-of3/spy14
for m in fast normal; do
  F=""; [ $m = fast ] && F=--fast
  echo "$(date -u +%FT%TZ) start $m" >> $O/run.log
  TT_VISIBLE_DEVICES=3 TT_BIO_LEASE_CARDS=3 TT_BIO_LEASE_HOLDER=worker:bxf-of3 timeout 1500 \
    /home/ttuser/tt-bio-dev/env/bin/python3 perf/bxf_of3/hostprof.py --tree $PWD --out $O/$m.json --repeat 4 $F \
    --label spy14_$m --spy /home/ttuser/.local/bin/py-spy > $O/$m.log 2>&1
  rc=$?; echo "$(date -u +%FT%TZ) end $m rc=$rc $(tail -1 $O/$m.log)" >> $O/run.log
done
echo "$(date -u +%FT%TZ) SPY14 DONE" >> $O/run.log
