#!/bin/bash
# kestrel-trimul512 module bench: real block-10 weights, BH normal set, T1 c512 / T2 512 arms, vs float64.
set -u
WT=/home/ttuser/.coworker/wt/kestrel-trimul512
OUT=/home/ttuser/conf/kestrel/work/trimul512/mod-$(git -C $WT rev-parse --short HEAD)
mkdir -p $OUT; cd $WT
export TT_VISIBLE_DEVICES=3 TT_BIO_LEASE_CARDS=2,3 TT_BIO_LEASE_HOLDER=worker:kestrel-trimul512 PYTHONPATH=$WT
PY=/home/ttuser/conf/kestrel/ttbio-venv/bin/python
SET=$($PY -c "from tt_bio import opendde as o; print(','.join(sorted(o.BH_NORMAL_LEVERS-{'trimul_t2w'})))")
echo "levers: $SET" > $OUT/set.txt
for n in 256 512 1024; do
  timeout 1800 $PY perf/spd_trimul/bench.py $OUT/n$n --n $n --valid $((n-6)) --cz 512 --hidden 512 --resid \
    --weights /home/ttuser/conf/kestrel/work/trimul512/tm_out_b10.pt --chip 3 --levers "$SET" \
    --arms base,lv:trimul_t2w,lv:trimul_t1_c512,lv:trimul_t1_c512+lv:trimul_t2w,lv:trimul_t1_c512+lv:trimul_t2w+lv:trimul_t1w8 \
    > $OUT/n$n.log 2>&1
  echo "n$n rc=$?" >> $OUT/done.txt
done
echo ALLDONE >> $OUT/done.txt
