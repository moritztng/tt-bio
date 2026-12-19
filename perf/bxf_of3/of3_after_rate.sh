#!/usr/bin/env bash
# bxf-of3: the aligned-deviation read, queued behind the rate cell so the two never share the card.
set -u
WT=/home/ttuser/.coworker/wt/bxf-of3
O=$WT/artifacts/bxf-of3/fmaligned
R=$WT/artifacts/bxf-of3/ratecell
mkdir -p $O; cd $WT
. $WT/perf/bxf_of3/card_gate.sh
for _ in $(seq 1 480); do [ -f $R/DONE ] && break; sleep 30; done
[ -f $R/DONE ] || { echo "$(date -u +%FT%TZ) rate cell never finished, not measuring" >> $O/lane.log; exit 1; }
export TT_VISIBLE_DEVICES=0 TT_BIO_LEASE_CARDS=0 TT_BIO_LEASE_HOLDER=worker:bxf-of3
export TT_BIO_LEASE_TIMEOUT=3600 PYTHONPATH=$WT TT_METAL_CACHE=$WT/.metal-cache-c0
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
for mode in fast normal; do
  f=""; [ $mode = fast ] && f=--fast
  of3_gate_wait 0 $O/lane.log 480 || exit 4
  timeout 2400 /home/ttuser/tt-bio-dev/env/bin/python3 perf/bxf_of3/foldmany_smoke.py \
      --tree $WT $f --out $O/$mode.json > $O/$mode.log 2>&1
  rc=$?; echo "$(date -u +%FT%TZ) $mode rc=$rc $(tr -d '\n' < $O/$mode.json 2>/dev/null | head -c 400)" >> $O/lane.log
done
touch $O/DONE
