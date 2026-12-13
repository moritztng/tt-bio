#!/usr/bin/env bash
# qb2, detached: T2_RNE fix tree (t2tree = wk/opendde-v2-confshift tip) on chip $1: 8c5h matched-draw arm (per-cycle z log)
# and plain 9LV4 / 28VJ folds with the pair-RNE switch on and off (plan_kcs8.txt), runs12.
set -u
C=$HOME/conf/opendde-v2/confshift; CHIP=${1:-3}; OWNER=fleet-opendde-v2-confshift
cd $C
python3 ~/spd/feed/book.py add $OWNER $CHIP 2400 --note 'opendde-v2-confshift T2_RNE fix arms'
KCS_TAPS_FILE=$C/up_8c5h_s42_cyc/taps_seed42.pt TT_BIO_TREE=$C/t2tree bash bin/run_kcs.sh bin/plan_kcs8.txt runs12 $CHIP $OWNER
python3 ~/spd/feed/book.py rm $OWNER
