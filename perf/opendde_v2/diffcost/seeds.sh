#!/usr/bin/env bash
# Is a rim bond reading a tilt or this seed's draw? Shipping vs a candidate on 7zj4 (OpenDDE-v2, BH normal) at the
# seeds quality graded on A100 and TT, 5 samples each, bond_radial and lDDT per seed. One card, one booking.
#   bash seeds.sh NAME SHIP_TREE NEW_TREE CARD     run from ~/conf/opendde-v2/diffcost; out seeds-NAME/, ends SEEDS-DONE
set -u
N=${1:?name}; S=$(readlink -f ${2:?ship tree}); T=$(readlink -f ${3:?new tree}); C=${4:?card}; OWN=fleet-opendde-v2-diffcost
cd $HOME/conf/opendde-v2/diffcost; K=$HOME/conf/opendde-v2
export TT_BIO=$K/ttbio-venv/bin/tt-bio; FB=$HOME/mol1-quality/env/fb/bin/python
O=$PWD/seeds-$N; mkdir -p $O; exec >> $O/seeds.log 2>&1
. "$T/perf/opendde-v2/diffcost/cardok.sh"
SEEDS="42 66 101 2024 8888"
echo "$(date -u +%FT%TZ) ship $(git -C $S rev-parse --short HEAD) new $(git -C $T rev-parse --short HEAD) card $C booked $(python3 ~/spd/feed/book.py add $OWN $C 4500 --note 'opendde-v2-diffcost 7zj4 seed spread')"
for a in ship:$S new:$T; do
  arm=${a%%:*}; tree=${a#*:}; mkdir -p $O/$arm; echo '{"paired":[{"id":"7zj4-assembly1"}]}' > $O/$arm/cases.json
  echo "$(date -u +%FT%TZ) RUN $arm"
  PYTHONPATH=$tree TT_BIO_LEASE_HOLDER=worker:$OWN bash $tree/perf/mol1_quality/run_tt.sh --book $OWN --lock-wait 1800 \
    --cases $O/$arm/cases.json --model opendde-v2 --args "--diffusion_samples 5 --checkpoint $K/drop/opendde_v2_rc_bf16.pt" \
    $HOME/mol1-quality/inputs $O/$arm "$SEEDS" $C || echo "rc=$? $arm"
done
python3 ~/spd/feed/book.py rm $OWN
for s in $SEEDS; do
  echo "== seed $s"
  $FB -I $T/perf/opendde-v2/diffcost/bond_radial.py $(for arm in ship new; do find $O/$arm -type d -name seed_$s | sed "s|^|$arm=|"; done)
done
echo "== pooled"; $FB -I $T/perf/opendde-v2/diffcost/bond_radial.py ship=$O/ship new=$O/new
for arm in ship new; do (cd $HOME/mol1-quality && PATH=$(dirname $FB):$PATH $FB $T/perf/opendde-v2/diffprec/lddt.py 7zj4-assembly1 sd$N-$arm=$O/$arm); done
echo "$(date -u +%FT%TZ) SEEDS-DONE"
