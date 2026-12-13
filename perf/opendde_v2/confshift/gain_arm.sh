#!/usr/bin/env bash
# pc: upstream fp32 trunk-only 8c5h s42 with every TriangleAttention update scaled by GAIN (device-measured ~0.98),
# then the upstream head on upstream coords (mix7.json) and z distance vs the upstream rows trunk (zdist_gain.log).
set -u
G=${1:-0.98}; K=$HOME/conf/opendde-v2; C=$K/confshift; cd $K/ref; O=$C/up_8c5h_s42_g${G}
OPENDDE_ROOT_DIR=$PWD/root nice -n 10 venv/bin/python -I $C/bin/up_capture.py --job $K/ref/inputs/8c5h-assembly1.json \
  --seed 42 --out $O --threads 11 --step 2 --sample 1 --triatt_gain $G --trunk_only > $O.log 2>&1
echo "$(date -u +%FT%TZ) gain $G rc=$?" >> $C/pc_arms.log
OPENDDE_ROOT_DIR=$PWD/root nice -n 10 venv/bin/python -I $C/bin/zdist.py $C/up_8c5h_s42_rows/conf_seed42.pt g$G=$O/conf_seed42.pt > $C/zdist_gain$G.log 2>&1
OPENDDE_ROOT_DIR=$PWD/root nice -n 10 venv/bin/python -I $C/bin/mix.py --gold $C/up_8c5h_s42/conf_seed42.pt \
  --order $C/up_8c5h_s42/dump/8c5h-assembly1/seed_42/predictions/8c5h-assembly1_sample_0.cif --set up=gold \
  --trunk g$G=$O/conf_seed42.pt --threads 6 --out $C/mix7_g$G.json > $C/mix7_g$G.log 2>&1
echo "$(date -u +%FT%TZ) gain $G mix rc=$?" >> $C/pc_arms.log
