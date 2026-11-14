#!/usr/bin/env bash
# pc, detached: T2_RNE (kcs8) and T2_RNE + tri-att tail RNE (kcs9) trunks on the upstream fp32 head, mix13.json + zdist_kcs9.log.
set -u
K=$HOME/conf/opendde-v2; C=$K/confshift; Q=/home/ttuser/conf/opendde-v2/confshift; O=$C/up_8c5h_s42_cyc
log(){ echo "$(date -u +%FT%TZ) $*" >> $C/pc_arms.log; }
tr=(); zd=()
for a in k_fix_ship:runs12/k_t2rne:k_t2rne k_t3:runs13/k_t3:k_t3; do
  IFS=: read -r _ run arm <<< "$a"
  mkdir -p $C/cache_$arm; scp -q "qb2:$Q/cache_$arm/*.pt" "qb2:$Q/$run/kcs.jsonl" $C/cache_$arm/
  scp -q "qb2:$Q/$run/log" $C/cache_$arm/fold.log
  e=$(ls $C/cache_$arm/*.pt | head -1); tr+=(--trunk "$arm=$e"); zd+=("$arm=$e")
done
e=$(ls $C/cache_k_fix_ship/*.pt | head -1); tr+=(--trunk "k_fix_ship=$e"); zd+=("k_fix_ship=$e")
cd $K/ref
OPENDDE_ROOT_DIR=$PWD/root nice -n 10 venv/bin/python -I $C/bin/zdist.py $O/conf_seed42.pt "${zd[@]}" > $C/zdist_kcs9.log 2>&1
OPENDDE_ROOT_DIR=$PWD/root nice -n 10 venv/bin/python -I $C/bin/mix.py --gold $C/up_8c5h_s42/conf_seed42.pt \
  --order $C/up_8c5h_s42/dump/8c5h-assembly1/seed_42/predictions/8c5h-assembly1_sample_0.cif --set up=gold \
  "${tr[@]}" --threads 6 --out $C/mix13.json > $C/mix13.log 2>&1
log "kcs9: mix13 rc=$?"
