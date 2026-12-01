#!/bin/bash
# Detached BH walk on qb2: wait for our book.py window on chips 2+3 (one p300 board), hold both chip flocks so nothing
# else opens the pair, walk opendde-v2 on chip 2 with chip 3 left idle. A freeze on one chip of a p300 takes its pair
# down, which is why both are booked and held. Files stay under ~/conf/opendde-v2 (700, embargo).
# usage: setsid nohup run.sh OWNER > /dev/null 2>&1 &
set -u
OWNER=${1:-fleet-opendde-v2-ceiling}
K=/home/ttuser/conf/opendde-v2; C=$K/ceiling; T=$C/tree; O=$C/walk
B=/home/ttuser/rfd4-size-old/perf/spd/book.py
mkdir -p $O; exec >> $O/run.log 2>&1
echo "$(date -u +%FT%TZ) waiting for $OWNER on chips 2,3"
until python3 $B active 2 | grep -qx "$OWNER" && python3 $B active 3 | grep -qx "$OWNER"; do
  python3 $B add $OWNER 2,3 14400 --note "opendde-v2-ceiling BH walk" > /dev/null  # moves earlier if the work ahead ends early
  sleep 60
done
exec 8> /home/ttuser/spd_qb2_chip2.lock 7> /home/ttuser/spd_qb2_chip3.lock
flock -w 3600 8 && flock -w 3600 7 || { echo "$(date -u +%FT%TZ) chip flock busy: $(fuser /home/ttuser/spd_qb2_chip[23].lock 2>&1)"; exit 75; }
echo "$(date -u +%FT%TZ) window open, flocks held, walking on chip 2 tree $(git -C $T rev-parse --short HEAD)"
cd $C && PYTHONPATH=$T TT_BIO_OPENDDE_V2_CONFORMERS=$K/fair/ccd_table.npz \
  $K/ttbio-venv/bin/python $T/perf/opendde_v2/ceiling/walk.py --card 2 --checkpoint $K/drop/opendde_v2_rc_bf16.pt \
  --python $K/ttbio-venv/bin/python --out $O 7>&- 8>&-
echo "$(date -u +%FT%TZ) walk rc $?"
