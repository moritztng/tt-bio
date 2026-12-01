#!/bin/bash
# capacity_gate for opendde-v2 on one QuietBox chip, inside our book.py window.
# usage: setsid nohup gate.sh OWNER CARD_TYPE CHIP [HOLD_CHIP] > /dev/null 2>&1 &
#   qb2 p300c: gate.sh fleet-opendde-v2-ceiling p300c 2 3   (chip 3 is chip 2's p300 partner, booked and held idle)
#   qb1 p150a: gate.sh fleet-opendde-v2-ceiling p150a 0     (a p150a is one chip, nothing to hold)
# Report only: the baseline is written with `capacity_gate.py --record-from REPORT`, so the cell carries the ceiling
# table of the tree that ran it and nothing on the box edits the repo. --no-card-reset: a reset takes a p300 pair down
# and is the operator's call. Files stay under ~/conf/opendde-v2 (700, embargo). The tree is $C/gtree, its own checkout.
set -u
OWNER=$1 TYPE=$2 CHIP=$3 HOLD=${4:-}
CHIPS=$CHIP${HOLD:+,$HOLD}
K=$HOME/conf/opendde-v2; C=$K/ceiling; T=$C/gtree; O=$C/gate
B=$HOME/spd/feed/book.py
BOX=$(case $(hostname) in tt-quietbox2) echo qb2;; *) echo qb1;; esac)
mkdir -p $O; exec >> $O/run.log 2>&1
echo "$(date -u +%FT%TZ) waiting for $OWNER on $BOX chips $CHIPS ($TYPE)"
booked() { for c in ${CHIPS//,/ }; do python3 $B active $c | grep -qx "$OWNER" || return 1; done; }
give_up=$(( $(date +%s) + 6*3600 ))  # a cardblocked chip refuses every add (rc 3); do not wait on it forever
until booked; do
  [ $(date +%s) -lt $give_up ] || { echo "$(date -u +%FT%TZ) no window in 6 h, giving up"; exit 75; }
  python3 $B add $OWNER $CHIPS 3600 --note "opendde-v2-ceiling capacity_gate $TYPE" > /dev/null
  sleep 60
done
# Every flock name the box's other users take for these chips (card* and chip* both exist on qb2).
fd=20
for c in ${CHIPS//,/ }; do for n in card chip; do
  eval "exec $fd> $HOME/spd_${BOX}_$n$c.lock"
  flock -w 3600 $fd || { echo "$(date -u +%FT%TZ) flock spd_${BOX}_$n$c busy"; python3 $B rm $OWNER > /dev/null; exit 75; }
  fd=$((fd+1))
done; done
echo "$(date -u +%FT%TZ) window open, gate on chip $CHIP tree $(git -C $T rev-parse --short HEAD 2>/dev/null || cat $T/.sha)"
# The child does not inherit the lock fds: an orphan it leaves behind must not keep the chips locked.
(for f in $(seq 20 $((fd-1))); do eval "exec $f>&-"; done
 cd $T && exec env TT_BIO_OPENDDE_V2=$K/drop/opendde_v2_rc_bf16.pt TT_BIO_OPENDDE_V2_CONFORMERS=$K/fair/ccd_table.npz \
  TT_BIO_LEASE_CARDS=$CHIP TT_BIO_LEASE_HOLDER=worker:opendde-v2-ceiling \
  timeout 7200 $K/ttbio-venv/bin/python scripts/capacity_gate.py --models opendde-v2 --workers localhost:$CHIP \
  --card-type $TYPE --no-card-reset --work-dir $O/work-$TYPE --report $O/report_$TYPE.json)
echo "$(date -u +%FT%TZ) gate rc $?"
python3 $B rm $OWNER > /dev/null
