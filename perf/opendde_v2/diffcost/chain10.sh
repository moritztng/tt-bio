#!/bin/bash
# Bet 1 alone on one BH card: 7zj4 s42 + 7wii regression (acc.sh), the 7zj4 s42 samples byte-compared with shipping's
# from seeds-b14 (35b6df357, no diffusion or trunk change to conf/opendde-v2 since), then the 512 full-fold A/B.
#   bash chain10.sh TREE SHIP_TREE CARD     from ~/conf/opendde-v2/diffcost; ends CHAIN10-DONE in chain10.log
T=$(readlink -f ${1:?tree}); S=$(readlink -f ${2:?ship tree}); C=${3:?card}
cd $HOME/conf/opendde-v2/diffcost; exec >> chain10.log 2>&1
echo "chain10 tree $(git -C $T rev-parse --short HEAD) ship $(git -C $S rev-parse --short HEAD) card $C $(date -u +%FT%TZ)"
bash $T/perf/opendde_v2/diffcost/acc.sh $T $C
O=acc-$(git -C $T rev-parse --short HEAD)/n; R=seeds-b14/ship
for f in $(cd $O && find . -path '*seed_42*' -name '*_sample_*.cif' | sort); do
  cmp -s $O/$f $R/$f && echo "same-as-ship $f" || echo "diff-from-ship $f"; done
bash $T/perf/opendde_v2/diffcost/split.sh abfold10 $C --fold --new $S --rounds 3 N B B N
echo "CHAIN10-DONE $(date -u +%FT%TZ)"
