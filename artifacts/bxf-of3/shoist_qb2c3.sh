#!/bin/bash
# bxf-of3: dit_shoist use-after-free probe, qb2 logical card 3 (idle, untimed, so the card-3 clock
# guard does not apply). Card 2 stays on the accuracy grade.
WT=/home/ttuser/.coworker/wt/bxf-of3
PY=/home/ttuser/tt-bio-dev/env/bin/python3
O=$WT/artifacts/bxf-of3/timeline
mkdir -p $O
cd $WT || exit 3
export TT_VISIBLE_DEVICES=3 TT_BIO_LEASE_CARDS=2,3 TT_BIO_LEASE_HOLDER=worker:bxf-of3
export TT_BIO_LEVERS=+dit_shoist
timeout 1200 $PY perf/bxf_of3/shoist_probe.py --out $O/shoist_fast_c3.json > $O/shoist_fast_c3.log 2>&1
echo "rc=$? $(date -u +%FT%TZ)" >> $O/shoist_fast_c3.log
