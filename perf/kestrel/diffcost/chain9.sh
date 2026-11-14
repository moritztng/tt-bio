#!/bin/bash
# Bets 1+4 (bet 3 dropped) on one BH card: accuracy + regression (acc.sh), then the full-fold 512 A/B vs shipping.
#   bash chain9.sh TREE CARD     from ~/conf/kestrel/diffcost; TREE = clone of the branch, tree-k = conf/kestrel 35b6df357
T=$(readlink -f ${1:?tree}); C=${2:?card}; cd $HOME/conf/kestrel/diffcost; exec >> chain9.log 2>&1
echo "chain9 tree $(git -C $T rev-parse --short HEAD) card $C $(date -u +%FT%TZ)"
bash $T/perf/kestrel/diffcost/acc.sh $T $C
bash $T/perf/kestrel/diffcost/split.sh abfold2 $C --fold --new tree-k --rounds 5 N B B N
echo "CHAIN9-DONE $(date -u +%FT%TZ)"
