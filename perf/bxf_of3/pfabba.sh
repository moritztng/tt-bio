#!/bin/bash
# One-process ABBA + digest check of the prefetch branch (wt/bxf-of3-pf) on qb2 card 3 (rough clock), after spy14.
cd /home/ttuser/.coworker/wt/bxf-of3
O=artifacts/bxf-of3/pfabba; mkdir -p $O
until grep -q "SPY14 DONE" artifacts/bxf-of3/spy14/run.log 2>/dev/null; do sleep 15; done
for S in 1 5; do
  echo "$(date -u +%FT%TZ) start samples=$S" >> $O/run.log
  TT_VISIBLE_DEVICES=3 TT_BIO_LEASE_CARDS=3 TT_BIO_LEASE_HOLDER=worker:bxf-of3 timeout 1800 \
    /home/ttuser/tt-bio-dev/env/bin/python3 perf/bxf_of3/rate.py --tree /home/ttuser/.coworker/wt/bxf-of3-pf \
    --inputs 9TH6_512,9W89_512,9W8A_512,9TY2_512,9W3L_512,9LV4_512 --fast --samples $S --abba \
    --out $O/s$S.json > $O/s$S.log 2>&1
  rc=$?; echo "$(date -u +%FT%TZ) end samples=$S rc=$rc $(grep ABBA $O/s$S.log)" >> $O/run.log
done
echo "$(date -u +%FT%TZ) PFABBA DONE" >> $O/run.log
