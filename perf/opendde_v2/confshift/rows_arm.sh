#!/usr/bin/env bash
# pc: upstream fp32 trunk-only 8c5h s42 recording every cycle's MSA rows + the last cycle's pairformer/MSA inputs,
# so a TT fold can replay upstream's draws and TT's pairformer can be fed upstream's exact last-cycle input.
set -u
K=$HOME/conf/opendde-v2; C=$K/confshift; cd $K/ref
OPENDDE_ROOT_DIR=$PWD/root nice -n 10 venv/bin/python -I $C/bin/up_capture.py --job $K/ref/inputs/8c5h-assembly1.json \
  --seed 42 --out $C/up_8c5h_s42_rows --threads 11 --step 2 --sample 1 --record_rows \
  --taps pf_in,msa_in,msa,template,-1 --trunk_only > $C/up_8c5h_s42_rows.log 2>&1
echo "$(date -u +%FT%TZ) rows rc=$?" >> $C/pc_arms.log
