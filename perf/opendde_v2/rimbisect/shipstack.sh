#!/usr/bin/env bash
# Rim on what will ship: confshift's fix dd4e2f8b4 under its own BH normal set, then the same tree minus PAIR16
# (= this row's fix stacked on it), 7zj4 at seeds 42/66/101/2024/8888, 5 samples each, same harness as z16b.sh.
#   bash shipstack.sh CARD    on qb2; waits for Z16B-DONE, appends to run/chain.log, ends SHIPSTACK-DONE
set -u
R=$HOME/conf/opendde-v2/rimbisect; K=$HOME/conf/opendde-v2; O=$R/run; GIT=$HOME/conf-git/tt-bio-opendde-v2.git
H=$(readlink -f $(dirname $0)/../../..); exec >> $O/chain.log 2>&1
OWN=fleet-opendde-v2-rimbisect; C=${1:?card}; FB=$HOME/mol1-quality/env/fb/bin/python; export TT_BIO=$K/ttbio-venv/bin/tt-bio
log() { echo "$(date -u +%FT%TZ) $*"; }
until grep -q Z16B-DONE $O/chain.log; do sleep 30; done
tree() { local t=$R/tree-$1; [ -d $t/.git ] || git clone -q $GIT $t; git -C $t fetch -q origin 2>/dev/null; git -C $t checkout -q --detach $1; echo $t; }
bh() { (cd $1 && timeout 300 env PYTHONPATH=$1 $K/ttbio-venv/bin/python -c \
  'import sys, tt_bio.opendde as o; print(",".join(sorted(o.BH_NORMAL_LEVERS - set(sys.argv[1:]))))' "${@:2}"); }
python3 ~/spd/feed/book.py add $OWN $C 1500 --note 'opendde-v2-rimbisect rim on the confshift stack' > /dev/null
run() {  # arm tree seeds levers
  local a=$1 t=$2 s=$3; mkdir -p $O/$a; echo '{"paired":[{"id":"7zj4-assembly1"}]}' > $O/$a/cases.json
  log "RUN $a $(git -C $t rev-parse --short HEAD) seeds $s TT_BIO_LEVERS=$4"
  TT_BIO_LEVERS=$4 PYTHONPATH=$t TT_BIO_LEASE_HOLDER=worker:$OWN bash $H/perf/mol1_quality/run_tt.sh --book $OWN \
    --lock-wait 1800 --cases $O/$a/cases.json --model opendde-v2 \
    --args "--diffusion_samples 5 --checkpoint $K/drop/opendde_v2_rc_bf16.pt" $HOME/mol1-quality/inputs $O/$a "$s" $C \
    | grep -E "TT-|chip" || true
  log "AICLK $a card $C median $(awk -v c=$((C+2)) '$c>0{print $c}' $O/$a/aiclk.log | sort -n | awk '{a[NR]=$1}END{print a[int((NR+1)/2)], "min", a[1], "n", NR}')"; }
TF=$(tree dd4e2f8b4); SEEDS="42 66 101 2024 8888"
run cs_ship $TF "$SEEDS" "$(bh $TF)"; run cs_nopair16 $TF "$SEEDS" "$(bh $TF dit_z16 dit_mask16)"
SHIP=$K/diffcost/seeds-b14/ship
for s in $SEEDS; do echo "== seed $s"; d() { find $1 -path '*/7zj4-assembly1/seed_'$s -type d | head -1; }
  $FB -I $R/bond_radial.py ship=$(d $SHIP) cs=$(d $O/cs_ship) cs_nop16=$(d $O/cs_nopair16); done
echo "== pooled shipstack"; $FB -I $R/bond_radial.py ship=$SHIP cs=$O/cs_ship cs_nop16=$O/cs_nopair16
python3 ~/spd/feed/book.py rm $OWN > /dev/null
log SHIPSTACK-DONE
