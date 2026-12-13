#!/usr/bin/env bash
# Is a rim bond reading a tilt or this seed's draw? Arms on 7zj4 (OpenDDE v2, BH normal) at the seeds quality graded on
# A100 and TT, 5 samples each, bond_radial and lDDT per seed. One card, one booking. An arm given a git tree is run
# (its engine on PYTHONPATH, this tree's harness); an arm given a results directory is only graded beside the others.
#   bash seeds.sh NAME CARD ARM=TREE|DIR ...    run from ~/conf/opendde-v2/diffcost; out seeds-NAME/, ends SEEDS-DONE
set -u
N=${1:?name}; C=${2:?card}; shift 2; OWN=fleet-opendde-v2-diffcost
T=$(readlink -f $(dirname $0)/../../..)
cd $HOME/conf/opendde-v2/diffcost; K=$HOME/conf/opendde-v2
export TT_BIO=$K/ttbio-venv/bin/tt-bio; FB=$HOME/mol1-quality/env/fb/bin/python
O=$PWD/seeds-$N; mkdir -p $O; exec >> $O/seeds.log 2>&1
. "$T/perf/opendde_v2/diffcost/cardok.sh"
SEEDS="42 66 101 2024 8888"; ARMS=()
echo "$(date -u +%FT%TZ) harness $(git -C $T rev-parse --short HEAD) card $C booked $(python3 ~/spd/feed/book.py add $OWN $C 4500 --note 'opendde-v2-diffcost 7zj4 seed spread')"
for a in "$@"; do
  arm=${a%%=*}; p=$(readlink -f ${a#*=})
  if [ ! -e $p/.git ]; then ARMS+=($arm=$p); echo "graded only $arm=$p"; continue; fi
  ARMS+=($arm=$O/$arm); mkdir -p $O/$arm; echo '{"paired":[{"id":"7zj4-assembly1"}]}' > $O/$arm/cases.json
  echo "$(date -u +%FT%TZ) RUN $arm $(git -C $p rev-parse --short HEAD)"
  PYTHONPATH=$p TT_BIO_LEASE_HOLDER=worker:$OWN bash $T/perf/mol1_quality/run_tt.sh --book $OWN --lock-wait 1800 \
    --cases $O/$arm/cases.json --model opendde-v2 --args "--diffusion_samples 5 --checkpoint $K/drop/opendde_v2_rc_bf16.pt" \
    $HOME/mol1-quality/inputs $O/$arm "$SEEDS" $C || echo "rc=$? $arm"
done
python3 ~/spd/feed/book.py rm $OWN
for s in $SEEDS; do
  echo "== seed $s"
  $FB -I $T/perf/opendde_v2/diffcost/bond_radial.py $(for a in "${ARMS[@]}"; do find ${a#*=} -type d -name seed_$s | sed "s|^|${a%%=*}=|"; done)
done
echo "== pooled"; $FB -I $T/perf/opendde_v2/diffcost/bond_radial.py "${ARMS[@]}"
for a in "${ARMS[@]}"; do (cd $HOME/mol1-quality && PATH=$(dirname $FB):$PATH $FB $T/perf/opendde_v2/diffprec/lddt.py 7zj4-assembly1 sd$N-${a%%=*}=${a#*=}); done
echo "$(date -u +%FT%TZ) SEEDS-DONE"
