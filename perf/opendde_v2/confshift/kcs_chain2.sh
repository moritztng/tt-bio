#!/usr/bin/env bash
# pc, detached: matched-draw TT arms with the trunk/MSA/template tri-attention on the HiFi SDPA route
# (TT_BIO_TRIATT_SDPA_HIFI_AB=all, tree ef1b14c3c + 8f0a78ac8 = qb2 hifitree), levers none and ship, plus a ship
# control; then the upstream fp32 head on upstream coords per trunk (mix6.json) and z distance (zdist_kcs2.log).
set -u
C=$HOME/conf/opendde-v2/confshift; W=/home/moritz/.coworker/wt/opendde-v2-confshift/perf/opendde_v2/confshift
CHIP=${1:-2}; OWNER=fleet-opendde-v2-confshift; Q=/home/ttuser/conf/opendde-v2/confshift; A="hifi ship ship_hifi"
log(){ echo "$(date -u +%FT%TZ) $*" >> $C/pc_arms.log; }
scp -q $W/run_kcs.sh $W/plan_kcs2.txt qb2:$Q/bin/ || { log "kcs2: ship failed"; exit 1; }
ssh qb2 "python3 ~/spd/feed/book.py add $OWNER $CHIP 4800 --note 'opendde-v2-confshift tri-att hifi arms'" >> $C/kcs_chain.out 2>&1
ssh qb2 "cd $Q && TT_BIO_TREE=$Q/hifitree bash bin/run_kcs.sh bin/plan_kcs2.txt runs6 $CHIP $OWNER" >> $C/kcs_chain.out 2>&1
log "kcs2: device arms rc=$?"
ssh qb2 "python3 ~/spd/feed/book.py rm $OWNER" >> $C/kcs_chain.out 2>&1
tr=(); zd=()
for a in $A; do
  mkdir -p $C/cache_k_$a; scp -q "qb2:$Q/cache_k_$a/*.pt" "qb2:$Q/runs6/k_$a/kcs.jsonl" $C/cache_k_$a/ 2>/dev/null
  scp -q "qb2:$Q/runs6/k_$a/log" $C/cache_k_$a/fold.log 2>/dev/null
  e=$(ls $C/cache_k_$a/*.pt 2>/dev/null | head -1); [ -n "$e" ] && { tr+=(--trunk "k_$a=$e"); zd+=("$a=$e"); }
done
cd $HOME/conf/opendde-v2/ref
OPENDDE_ROOT_DIR=$PWD/root nice -n 10 venv/bin/python -I $C/bin/zdist.py $C/up_8c5h_s42_rows/conf_seed42.pt "${zd[@]}" > $C/zdist_kcs2.log 2>&1
OPENDDE_ROOT_DIR=$PWD/root nice -n 10 venv/bin/python -I $C/bin/mix.py --gold $C/up_8c5h_s42/conf_seed42.pt \
  --order $C/up_8c5h_s42/dump/8c5h-assembly1/seed_42/predictions/8c5h-assembly1_sample_0.cif --set up=gold \
  "${tr[@]}" --threads 6 --out $C/mix6.json > $C/mix6.log 2>&1
log "kcs2: mix6 rc=$?"
