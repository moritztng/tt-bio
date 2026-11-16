#!/usr/bin/env bash
# pc: upstream trunk-only arms (step 2, sample 1), plain + bf16-rounded, for the confshift mix.
set -u
K=$HOME/conf/opendde-v2; C=$K/confshift; cd $K/ref
arm() { OPENDDE_ROOT_DIR=$PWD/root nice -n 10 venv/bin/python -I $C/bin/up_capture.py --job $K/ref/inputs/8c5h-assembly1.json \
  --seed 42 --out $C/up_8c5h_s42_t$1 --threads $2 --round $1 --step 2 --sample 1 --taps msa,template,0,12,24,-1 --trunk_only > $C/up_8c5h_s42_t$1.log 2>&1
  rc=$?; echo "$(date -u +%FT%TZ) round=$1 rc=$rc" >> $C/pc_arms.log; }
arm z 11
arm sz 11
arm none 11
echo ALL-DONE >> $C/pc_arms.log
