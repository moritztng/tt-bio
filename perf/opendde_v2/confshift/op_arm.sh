#!/usr/bin/env bash
# pc: upstream trunk-only arm with every pair residual rounded to bf16 (round=op), then mix pTM on upstream coords.
set -u
K=$HOME/conf/opendde-v2; C=$K/confshift; cd $K/ref
OPENDDE_ROOT_DIR=$PWD/root nice -n 10 venv/bin/python -I $C/bin/up_capture.py --job $K/ref/inputs/8c5h-assembly1.json \
  --seed 42 --out $C/up_8c5h_s42_top --threads 11 --round op --step 2 --sample 1 --taps msa,template,0,12,24,-1 --trunk_only > $C/up_8c5h_s42_top.log 2>&1
rc=$?; echo "$(date -u +%FT%TZ) round=op rc=$rc" >> $C/pc_arms.log
cd $C
G=$C/up_8c5h_s42/conf_seed42.pt
$K/ref/venv/bin/python -I bin/zdist.py $G op=up_8c5h_s42_top/conf_seed42.pt rz=up_8c5h_s42_tz/conf_seed42.pt > zdist_op.log 2>&1
cd $K/ref
OPENDDE_ROOT_DIR=$PWD/root nice -n 10 venv/bin/python -I $C/bin/mix.py --gold $G --order $C/up_8c5h_s42/dump/8c5h-assembly1/seed_42/predictions/8c5h-assembly1_sample_0.cif \
  --set up=gold --trunk rop=$C/up_8c5h_s42_top/conf_seed42.pt --trunk rop_z=$C/up_8c5h_s42_top/conf_seed42.pt:z_trunk --threads 4 --out $C/mix4.json > $C/mix4.log 2>&1
echo "$(date -u +%FT%TZ) mix4 rc=$?" >> $C/pc_arms.log
