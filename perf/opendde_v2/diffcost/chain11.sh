#!/bin/bash
# chain10's remainder with the 767f2cd2d seed control spliced in before the fold A/B (D-ko-240): wait for chain10's
# acc.sh, byte-compare bet 1's 7zj4 s42 samples with shipping's, run 767f2cd2d (diffprec's tree) at the 5 seeds graded
# beside seeds-b14/ship, then the 512 full-fold A/B. seeds.sh runs from the tree holding this script.
#   bash chain11.sh TREE SHIP_TREE CTRL_TREE CARD ACC_PID    from ~/conf/opendde-v2/diffcost; ends CHAIN11-DONE in chain11.log
H=$(readlink -f $(dirname $0)/../../..)
T=$(readlink -f ${1:?tree}); S=$(readlink -f ${2:?ship tree}); Q=$(readlink -f ${3:?control tree}); C=${4:?card}; P=${5:?acc pid}
cd $HOME/conf/opendde-v2/diffcost; exec >> chain11.log 2>&1
echo "chain11 tree $(git -C $T rev-parse --short HEAD) ship $(git -C $S rev-parse --short HEAD) ctrl $(git -C $Q rev-parse --short HEAD) card $C waits acc pid $P $(date -u +%FT%TZ)"
while kill -0 $P 2>/dev/null; do sleep 30; done
O=acc-$(git -C $T rev-parse --short HEAD)/n; R=seeds-b14/ship
for f in $(cd $O && find . -path '*seed_42*' -name '*_sample_*.cif' | sort); do
  cmp -s $O/$f $R/$f && echo "same-as-ship $f" || echo "diff-from-ship $f"; done
bash $H/perf/opendde_v2/diffcost/seeds.sh c767 $C d767=$Q ship=$R
echo "SEEDS c767 $(date -u +%FT%TZ)"
bash $T/perf/opendde_v2/diffcost/split.sh abfold10 $C --fold --new $S --rounds 3 N B B N
echo "CHAIN11-DONE $(date -u +%FT%TZ)"
