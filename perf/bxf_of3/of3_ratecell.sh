#!/usr/bin/env bash
# bxf-of3: the fold_many rate cell through the serving path, qb2 card 0, under benchlock.
# Width 1 and width 6 in one lane so the comparison carries no cross-session drift.
#
# Every leg is gated on the card arbiter AND the cardblock (see card_gate.sh) before it opens
# the device, and a leg that dies in `ttnn.open_device` is retried once: on 2026-12-18 both
# fast legs died there with a umd pin_or_map_iommu throw while three other TT jobs were opening
# devices on the box, which is a race to retry, not a result to record.
set -u
WT=/home/ttuser/.coworker/wt/bxf-of3
PY=/home/ttuser/tt-bio-dev/env/bin/python3
O=$WT/artifacts/bxf-of3/ratecell
IN=28VJ_512,9DBP_512,9HL2_512,9LLG_512,9LV4_512,9PCQ_512,9TH6_512,9TY2_512,9W3L_512,9W89_512,9W8A_512
mkdir -p $O
cd $WT
. $WT/perf/bxf_of3/card_gate.sh
of3_gate_wait 0 $O/lane.log 480 || exit 4
export TT_VISIBLE_DEVICES=0 TT_BIO_LEASE_CARDS=0 TT_BIO_LEASE_HOLDER=worker:bxf-of3
export TT_BIO_LEASE_TIMEOUT=3600 PYTHONPATH=$WT TT_METAL_CACHE=$WT/.metal-cache-c0
export TT_BIO_CACHE=/home/ttuser/bzg/cache BOLTZ_CACHE=/home/ttuser/bzg/cache
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
for mode in fast normal; do
  f=""; [ $mode = fast ] && f=--fast
  for leg in w1a:1 w4:4 w6:6 w1b:1; do
    tag=${leg%%:*}; W=${leg##*:}
    for try in 1 2; do
      of3_gate_wait 0 $O/lane.log 480 || exit 4
      echo "$(date -u +%FT%TZ) start $mode-$tag width=$W try=$try load=$(cut -d' ' -f1-3 /proc/loadavg)" >> $O/lane.log
      /home/ttuser/.coworker/scripts/benchlock.sh bxf-of3 -- \
        timeout 3600 $PY perf/bxf_of3/rate.py --tree $WT --data /home/ttuser/spd-data \
          --inputs $IN $f --samples 1 --width $W --passes 2 \
          --out $O/$mode-$tag.json > $O/$mode-$tag.log 2>&1
      rc=$?
      echo "$(date -u +%FT%TZ) end $mode-$tag try=$try rc=$rc $(grep -h 'RATE' $O/$mode-$tag.log | tail -1)" >> $O/lane.log
      [ $rc -eq 0 ] && break
      grep -q 'pin_or_map\|open_device' $O/$mode-$tag.log || break
      sleep 120
    done
  done
done
touch $O/DONE
