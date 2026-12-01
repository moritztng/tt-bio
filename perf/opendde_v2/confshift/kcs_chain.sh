#!/usr/bin/env bash
# pc, detached: wait for the upstream rows capture, ship its taps + injsite to qb2, run the matched-draw TT arms on one
# booked chip, pull the trunks back and score them with the upstream fp32 head on upstream coords (mix5.json).
set -u
C=$HOME/conf/opendde-v2/confshift; W=/home/moritz/.coworker/wt/opendde-v2-confshift/perf/opendde_v2/confshift
CHIP=${1:-2}; OWNER=fleet-opendde-v2-confshift; Q=/home/ttuser/conf/opendde-v2/confshift
log(){ echo "$(date -u +%FT%TZ) $*" >> $C/pc_arms.log; }
until grep -q "rows rc=" $C/pc_arms.log; do sleep 60; done
grep -q "rows rc=0" $C/pc_arms.log || { log "kcs: rows capture failed"; exit 1; }
cd $HOME/conf/opendde-v2/ref
venv/bin/python -I $C/bin/zdist.py $C/up_8c5h_s42/conf_seed42.pt rows=$C/up_8c5h_s42_rows/conf_seed42.pt > $C/zdist_rows.log 2>&1
ssh qb2 "mkdir -p $Q/up_8c5h_s42_rows $Q/injsite" && scp -q $C/up_8c5h_s42_rows/taps_seed42.pt qb2:$Q/up_8c5h_s42_rows/ \
  && scp -q $W/injsite/sitecustomize.py qb2:$Q/injsite/ && scp -q $W/run_kcs.sh $W/plan_kcs.txt qb2:$Q/bin/ || { log "kcs: ship failed"; exit 1; }
ssh qb2 "python3 ~/spd/feed/book.py add $OWNER $CHIP 4800 --note 'opendde-v2-confshift matched-draw arms'" >> $C/kcs_chain.out 2>&1
ssh qb2 "cd $Q && TT_BIO_TREE=$Q/tree bash bin/run_kcs.sh bin/plan_kcs.txt runs5 $CHIP $OWNER" >> $C/kcs_chain.out 2>&1
log "kcs: device arms rc=$?"
ssh qb2 "python3 ~/spd/feed/book.py rm $OWNER" >> $C/kcs_chain.out 2>&1
tr=()
for a in replay pfin msain; do
  mkdir -p $C/cache_k_$a; scp -q "qb2:$Q/cache_k_$a/*.pt" "qb2:$Q/runs5/k_$a/kcs.jsonl" $C/cache_k_$a/ 2>/dev/null
  e=$(ls $C/cache_k_$a/*.pt 2>/dev/null | head -1); [ -n "$e" ] && tr+=(--trunk "k_$a=$e")
done
OPENDDE_ROOT_DIR=$PWD/root nice -n 10 venv/bin/python -I $C/bin/zdist.py $C/up_8c5h_s42_rows/conf_seed42.pt \
  $(for a in replay pfin msain; do e=$(ls $C/cache_k_$a/*.pt 2>/dev/null | head -1); [ -n "$e" ] && echo "$a=$e"; done) > $C/zdist_kcs.log 2>&1
OPENDDE_ROOT_DIR=$PWD/root nice -n 10 venv/bin/python -I $C/bin/mix.py --gold $C/up_8c5h_s42/conf_seed42.pt \
  --order $C/up_8c5h_s42/dump/8c5h-assembly1/seed_42/predictions/8c5h-assembly1_sample_0.cif --set up=gold \
  --trunk rows=$C/up_8c5h_s42_rows/conf_seed42.pt "${tr[@]}" --threads 6 --out $C/mix5.json > $C/mix5.log 2>&1
log "kcs: mix5 rc=$?"
