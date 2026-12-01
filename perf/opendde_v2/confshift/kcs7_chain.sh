#!/usr/bin/env bash
# pc, detached: the fix tree with ship levers and the fused tails' RNE switches on (plan_kcs7.txt), mix12.json + zdist_kcs7.log.
#   bash kcs7_chain.sh [CHIP]
set -u
K=$HOME/conf/opendde-v2; C=$K/confshift; W=/home/moritz/.coworker/wt/opendde-v2-confshift/perf/opendde_v2/confshift
CHIP=${1:-2}; OWNER=fleet-opendde-v2-confshift; Q=/home/ttuser/conf/opendde-v2/confshift; O=$C/up_8c5h_s42_cyc
log(){ echo "$(date -u +%FT%TZ) $*" >> $C/pc_arms.log; }
cp $W/up_capture.py $C/bin/up_capture.py
if [ ! -s $O/taps_seed42.pt ]; then
  cd $K/ref
  OPENDDE_ROOT_DIR=$PWD/root nice -n 10 venv/bin/python -I $C/bin/up_capture.py --job $K/ref/inputs/8c5h-assembly1.json \
    --seed 42 --out $O --threads 11 --step 2 --sample 1 --record_rows --taps pf_in_all,pf_out_all,msa_in \
    --trunk_only > $O.log 2>&1
  log "kcs7: upstream rc=$?"
  OPENDDE_ROOT_DIR=$PWD/root nice -n 10 venv/bin/python -I $C/bin/zdist.py $C/up_8c5h_s42_rows/conf_seed42.pt \
    cyc=$O/conf_seed42.pt > $C/zdist_cyc_determinism.log 2>&1
fi
[ -s $O/taps_seed42.pt ] || { log "kcs7: no taps"; exit 1; }
sz=$(stat -c %s $O/taps_seed42.pt)
[ "$(ssh qb2 "stat -c %s $Q/up_8c5h_s42_cyc/taps_seed42.pt 2>/dev/null")" = "$sz" ] \
  || { ssh qb2 "mkdir -p $Q/up_8c5h_s42_cyc" && scp -q $O/taps_seed42.pt qb2:$Q/up_8c5h_s42_cyc/; } \
  && scp -q $W/run_kcs.sh $W/plan_kcs7.txt $W/../rne_add.py qb2:$Q/bin/ && scp -q $W/injsite/sitecustomize.py qb2:$Q/injsite/ \
  || { log "kcs7: ship failed"; exit 1; }
ssh qb2 "python3 ~/spd/feed/book.py add $OWNER $CHIP 2400 --note 'opendde-v2-confshift fused-tail RNE arms on the fix tree'" >> $C/kcs7_chain.out 2>&1
ssh qb2 "cd $Q && KCS_TAPS_FILE=$Q/up_8c5h_s42_cyc/taps_seed42.pt TT_BIO_TREE=$Q/hifitree bash bin/run_kcs.sh bin/plan_kcs7.txt runs11 $CHIP $OWNER" >> $C/kcs7_chain.out 2>&1
log "kcs7: device arms rc=$?"
ssh qb2 "python3 ~/spd/feed/book.py rm $OWNER" >> $C/kcs7_chain.out 2>&1
tr=(); zd=()
for a in $(awk '{print $1}' $W/plan_kcs7.txt); do
  mkdir -p $C/cache_$a; scp -q "qb2:$Q/cache_$a/*.pt" "qb2:$Q/runs11/$a/kcs.jsonl" $C/cache_$a/ 2>/dev/null
  scp -q "qb2:$Q/runs11/$a/log" $C/cache_$a/fold.log 2>/dev/null
  e=$(ls $C/cache_$a/*.pt 2>/dev/null | head -1); [ -n "$e" ] && { tr+=(--trunk "$a=$e"); zd+=("$a=$e"); }
done
cd $K/ref
OPENDDE_ROOT_DIR=$PWD/root nice -n 10 venv/bin/python -I $C/bin/zdist.py $O/conf_seed42.pt "${zd[@]}" > $C/zdist_kcs7.log 2>&1
OPENDDE_ROOT_DIR=$PWD/root nice -n 10 venv/bin/python -I $C/bin/mix.py --gold $C/up_8c5h_s42/conf_seed42.pt \
  --order $C/up_8c5h_s42/dump/8c5h-assembly1/seed_42/predictions/8c5h-assembly1_sample_0.cif --set up=gold \
  "${tr[@]}" --threads 6 --out $C/mix12.json > $C/mix12.log 2>&1
log "kcs7: mix12 rc=$?"
