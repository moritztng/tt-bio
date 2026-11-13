#!/bin/bash
# chain7 split in two cards: fair-tt took card 1 until 19:32Z, so HEAD's accuracy runs on card ACC (own arbiter owner)
# while the 512 A/B vs bet 1 waits for card AB; then the addcmul dtype probe on AB (diagnostic only).
#   bash chain8.sh ACC AB     from ~/conf/opendde-v2/diffcost; tree-f = HEAD clone, tree-c = bet 1 (2a6f5e965)
A=${1:?acc card}; C=${2:?ab card}; cd $HOME/conf/opendde-v2/diffcost; OWN=fleet-opendde-v2-diffcost; B="python3 $HOME/spd/feed/book.py"
K=$HOME/conf/opendde-v2; exec >> chain8.log 2>&1
echo "chain8 acc card $A ab card $C tree-f $(git -C tree-f rev-parse --short HEAD) $(date -u +%FT%TZ)"
setsid bash tree-f/perf/opendde-v2/diffcost/acc.sh tree-f $A "" $OWN-acc < /dev/null &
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
echo "probe rc $? $(date -u +%FT%TZ)"; $B rm $OWN; wait
echo "CHAIN8-DONE $(date -u +%FT%TZ)"
