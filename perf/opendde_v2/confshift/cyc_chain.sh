#!/usr/bin/env bash
# pc, detached: per-cycle stage bisect of the confidence shift. Upstream fp32 trunk-only 8c5h s42 recording every
# cycle's MSA rows and pairformer input/output, then TT folds on qb2 that replay those rows and swap upstream's state in
# at one cycle (plan_kcs3.txt), the upstream head on upstream coords per trunk (mix8.json) and z distance (zdist_kcs3.log).
#   bash cyc_chain.sh [CHIP]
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
  log "cyc: upstream rc=$?"
  OPENDDE_ROOT_DIR=$PWD/root nice -n 10 venv/bin/python -I $C/bin/zdist.py $C/up_8c5h_s42_rows/conf_seed42.pt \
    cyc=$O/conf_seed42.pt > $C/zdist_cyc_determinism.log 2>&1
fi
[ -s $O/taps_seed42.pt ] || { log "cyc: no taps"; exit 1; }
ssh qb2 "mkdir -p $Q/up_8c5h_s42_cyc" && scp -q $O/taps_seed42.pt qb2:$Q/up_8c5h_s42_cyc/ \
  && scp -q $W/run_kcs.sh $W/plan_kcs3.txt qb2:$Q/bin/ && scp -q $W/injsite/sitecustomize.py qb2:$Q/injsite/ \
  || { log "cyc: ship failed"; exit 1; }
ssh qb2 "python3 ~/spd/feed/book.py add $OWNER $CHIP 2700 --note 'opendde-v2-confshift per-cycle injection arms'" >> $C/cyc_chain.out 2>&1
ssh qb2 "cd $Q && KCS_TAPS_FILE=$Q/up_8c5h_s42_cyc/taps_seed42.pt TT_BIO_TREE=$Q/hifitree bash bin/run_kcs.sh bin/plan_kcs3.txt runs7 $CHIP $OWNER" >> $C/cyc_chain.out 2>&1
log "cyc: device arms rc=$?"
ssh qb2 "python3 ~/spd/feed/book.py rm $OWNER" >> $C/cyc_chain.out 2>&1
tr=(); zd=()
for a in $(awk '{print $1}' $W/plan_kcs3.txt); do
  mkdir -p $C/cache_$a; scp -q "qb2:$Q/cache_$a/*.pt" "qb2:$Q/runs7/$a/kcs.jsonl" $C/cache_$a/ 2>/dev/null
  scp -q "qb2:$Q/runs7/$a/log" $C/cache_$a/fold.log 2>/dev/null
  e=$(ls $C/cache_$a/*.pt 2>/dev/null | head -1); [ -n "$e" ] && { tr+=(--trunk "$a=$e"); zd+=("$a=$e"); }
done
cd $K/ref
OPENDDE_ROOT_DIR=$PWD/root nice -n 10 venv/bin/python -I $C/bin/zdist.py $O/conf_seed42.pt "${zd[@]}" > $C/zdist_kcs3.log 2>&1
OPENDDE_ROOT_DIR=$PWD/root nice -n 10 venv/bin/python -I $C/bin/mix.py --gold $C/up_8c5h_s42/conf_seed42.pt \
  --order $C/up_8c5h_s42/dump/8c5h-assembly1/seed_42/predictions/8c5h-assembly1_sample_0.cif --set up=gold \
  "${tr[@]}" --threads 6 --out $C/mix8.json > $C/mix8.log 2>&1
log "cyc: mix8 rc=$?"
