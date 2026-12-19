#!/bin/bash
# Per-stage timeline (fold_timeline.py) of the NEW default sets, after pfabba, qb2 card 3 (attribution only).
WT=/home/ttuser/.coworker/wt/bxf-of3; cd $WT; O=artifacts/bxf-of3/tl14; mkdir -p $O
until grep -q "PFABBA DONE" artifacts/bxf-of3/pfabba/run.log 2>/dev/null; do sleep 15; done
for m in fast normal; do F=""; [ $m = fast ] && F=--fast
  echo "$(date -u +%FT%TZ) start $m" >> $O/run.log
  TT_VISIBLE_DEVICES=3 TT_BIO_LEASE_CARDS=3 TT_BIO_LEASE_HOLDER=worker:bxf-of3 timeout 900 \
    /home/ttuser/tt-bio-dev/env/bin/python3 perf/bxf_of3/fold_timeline.py $F --out $O/$m.json > $O/$m.log 2>&1
  rc=$?; echo "$(date -u +%FT%TZ) end $m rc=$rc" >> $O/run.log
done
echo "$(date -u +%FT%TZ) TL14 DONE" >> $O/run.log
