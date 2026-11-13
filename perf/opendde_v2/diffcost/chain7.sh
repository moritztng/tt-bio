#!/bin/bash
# diffcost after chain6 hit faulted chip 3: accuracy of HEAD (bets 1+3+4) first, since a failed bond curve voids the
# A/B; then the 512 A/B vs bet 1; then the addcmul dtype probe (diagnostic only).
#   bash chain7.sh CARD     from ~/conf/opendde-v2/diffcost; tree-f = HEAD clone, tree-c = bet 1 (2a6f5e965)
C=${1:?card}; cd $HOME/conf/opendde-v2/diffcost; OWN=fleet-opendde-v2-diffcost; B="python3 $HOME/spd/feed/book.py"
K=$HOME/conf/opendde-v2; exec >> chain7.log 2>&1
. tree-f/perf/opendde-v2/diffcost/cardok.sh
echo "chain7 card $C tree-f $(git -C tree-f rev-parse --short HEAD) $(date -u +%FT%TZ)"
bash tree-f/perf/opendde-v2/diffcost/acc.sh tree-f $C
bash tree-f/perf/opendde-v2/diffcost/split.sh ab5 $C --new tree-c --rounds 3 N B N B
. tree-f/perf/opendde-v2/diffcost/cardok.sh
while :; do
  read s e < <($B add $OWN $C 900 --note "opendde-v2-diffcost addcmul probe")
  $B active $C --except $OWN >/dev/null 2>&1 || { [ $(date +%s) -ge $s ] && break; }
  sleep 60
done
L=$(readlink -f $(ls $HOME/spd_*_card$C.lock $HOME/spd_*_chip$C.lock 2>/dev/null | head -1))
( flock -w 1800 9 || exit 75
  cd tree-f && TT_VISIBLE_DEVICES=$C TT_BIO_LEASE_CARDS=$C TT_BIO_LEASE_HOLDER=worker:$OWN PYTHONPATH=$PWD \
    timeout 600 $K/ttbio-venv/bin/python perf/opendde-v2/diffcost/addcmul_probe.py ) 9> "$L" > probe.log 2>&1
echo "probe rc $? $(date -u +%FT%TZ)"; $B rm $OWN
echo "CHAIN7-DONE $(date -u +%FT%TZ)"
