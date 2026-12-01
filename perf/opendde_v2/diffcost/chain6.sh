#!/bin/bash
# diffcost after bet 2's failure: addcmul dtype probe, then A/B of HEAD (bets 1+3+4) vs bet 1, then HEAD's accuracy.
#   bash chain6.sh CARD     from ~/conf/opendde-v2/diffcost; tree-f = HEAD clone, tree-c = bet 1 (2a6f5e965)
C=${1:?card}; cd $HOME/conf/opendde-v2/diffcost; OWN=fleet-opendde-v2-diffcost; B="python3 $HOME/spd/feed/book.py"
K=$HOME/conf/opendde-v2; exec >> chain6.log 2>&1
echo "chain6 card $C tree-f $(git -C tree-f rev-parse --short HEAD) $(date -u +%FT%TZ)"
while :; do
  read s e < <($B add $OWN $C 900 --note "opendde-v2-diffcost addcmul probe")
  $B active $C --except $OWN >/dev/null 2>&1 || { [ $(date +%s) -ge $s ] && break; }
  sleep 60
done
L=$(readlink -f $(ls $HOME/spd_*_card$C.lock $HOME/spd_*_chip$C.lock 2>/dev/null | head -1))
( flock -w 1800 9 || exit 75
  cd tree-f && TT_VISIBLE_DEVICES=$C TT_BIO_LEASE_CARDS=$C TT_BIO_LEASE_HOLDER=worker:$OWN PYTHONPATH=$PWD \
    timeout 600 $K/ttbio-venv/bin/python perf/opendde_v2/diffcost/addcmul_probe.py ) 9> "$L" > probe.log 2>&1
echo "probe rc $? $(date -u +%FT%TZ)"; $B rm $OWN
bash tree-f/perf/opendde_v2/diffcost/split.sh ab5 $C --new tree-c --rounds 3 N B N B
bash tree-f/perf/opendde_v2/diffcost/acc.sh tree-f $C
echo "CHAIN6-DONE $(date -u +%FT%TZ)"
