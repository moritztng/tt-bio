#!/bin/bash
# capacity_gate for opendde-v2 on qb2's p300c pair 2+3 (chip 2 runs, chip 3 held idle), inside our book.py window.
# Report only: the baseline is written on pc with `capacity_gate.py --record-from REPORT`, so the cell carries the
# ceiling table of the tree that ran it and nothing on qb2 edits the repo. --no-card-reset: a reset takes the pair
# down and is the operator's call. Files stay under ~/conf/opendde-v2 (700, embargo).
# usage: setsid nohup gate.sh OWNER > /dev/null 2>&1 &
set -u
OWNER=${1:-fleet-opendde-v2-ceiling}
K=/home/ttuser/conf/opendde-v2; C=$K/ceiling; T=$C/gtree; O=$C/gate  # gtree: its own checkout, the walk imports from tree
B=/home/ttuser/rfd4-size-old/perf/spd/book.py
mkdir -p $O; exec >> $O/run.log 2>&1
echo "$(date -u +%FT%TZ) waiting for $OWNER on chips 2,3"
until python3 $B active 2 | grep -qx "$OWNER" && python3 $B active 3 | grep -qx "$OWNER"; do
  python3 $B add $OWNER 2,3 3600 --note "opendde-v2-ceiling capacity_gate" > /dev/null
  sleep 60
done
exec 8> /home/ttuser/spd_qb2_chip2.lock 7> /home/ttuser/spd_qb2_chip3.lock
flock -w 3600 8 && flock -w 3600 7 || { echo "$(date -u +%FT%TZ) chip flock busy"; exit 75; }
echo "$(date -u +%FT%TZ) window open, gate on chip 2 tree $(git -C $T rev-parse --short HEAD)"
cd $T && TT_BIO_OPENDDE_V2=$K/drop/opendde_v2_rc_bf16.pt TT_BIO_OPENDDE_V2_CONFORMERS=$K/fair/ccd_table.npz \
  TT_BIO_LEASE_CARDS=2 TT_BIO_LEASE_HOLDER=worker:opendde-v2-ceiling \
  timeout 7200 $K/ttbio-venv/bin/python scripts/capacity_gate.py --models opendde-v2 --workers localhost:2 \
  --card-type p300c --no-card-reset --work-dir $O/work --report $O/report_p300c.json 7>&- 8>&-
echo "$(date -u +%FT%TZ) gate rc $?"
python3 $B rm $OWNER > /dev/null
