#!/usr/bin/env bash
# qb2, detached: after kcs8, the trimul T2 + tri-att tail fix tree (t3tree = wk/opendde-v2-confshift dd4e2f8b4) on chip $1:
# 8c5h matched draws (per-cycle z log) and plain ship folds of 9LV4 / 28VJ (plan_kcs9.txt), runs13.
set -u
C=$HOME/conf/opendde-v2/confshift; CHIP=${1:-3}; OWNER=fleet-opendde-v2-confshift
cd $C
while pgrep -f kcs8_qb2.sh > /dev/null; do sleep 20; done
python3 ~/spd/feed/book.py add $OWNER $CHIP 2400 --note 'opendde-v2-confshift T2+triatt RNE fix arms'
KCS_TAPS_FILE=$C/up_8c5h_s42_cyc/taps_seed42.pt TT_BIO_TREE=$C/t3tree bash bin/run_kcs.sh bin/plan_kcs9.txt runs13 $CHIP $OWNER
python3 ~/spd/feed/book.py rm $OWNER
