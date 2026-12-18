#!/usr/bin/env bash
# bxf-of3: batch-vs-single parity on two REAL, DIFFERENT targets, queued behind the rate cell
# and the aligned-RMSD smoke so the three never share the card.
#
# A = 9HL2_512 (4095 atoms, nb 128) pads to NP 4096 with or without the atom-block bucket, so
# any deviation in A is the member axis, not A's own extra pad blocks. B = 28VJ_512 (3952
# atoms, nb 124) is the member that could not be batched with it at all before the bucket.
set -u
WT=/home/ttuser/.coworker/wt/bxf-of3
PY=/home/ttuser/tt-bio-dev/env/bin/python3
O=$WT/artifacts/bxf-of3/bparity
WAIT_FOR=$WT/artifacts/bxf-of3/fmaligned/DONE
mkdir -p $O
L=$O/lane.log
export TT_VISIBLE_DEVICES=0 TT_BIO_LEASE_CARDS=0 TT_BIO_LEASE_HOLDER=worker:bxf-of3
export TT_BIO_LEASE_TIMEOUT=7200
export TT_METAL_CACHE=$WT/.metal-cache-c0 PYTHONPATH=$WT
cd $WT
. $WT/perf/bxf_of3/card_gate.sh
echo "$(date -u +%FT%TZ) lane start, waiting on $WAIT_FOR" >> $L
for i in $(seq 1 2880); do           # up to 8 h at 10 s
  [ -f "$WAIT_FOR" ] && break
  sleep 10
done
[ -f "$WAIT_FOR" ] || { echo "$(date -u +%FT%TZ) GAVE UP waiting" >> $L; exit 3; }
for mode in fast normal; do
  FASTARG=""; [ "$mode" = fast ] && FASTARG="--fast"
  of3_gate_wait 0 $L 480 || exit 4
  echo "$(date -u +%FT%TZ) start $mode load=$(cut -d' ' -f1-3 /proc/loadavg)" >> $L
  timeout 5400 $PY perf/bxf_of3/batch_parity.py --tree $WT --data /home/ttuser/spd-data \
      --a 9HL2_512 --b 28VJ_512 $FASTARG --out $O/$mode.json > $O/$mode.log 2>&1
  rc=$?
  echo "$(date -u +%FT%TZ) end $mode rc=$rc $(tr -d '\n' < $O/$mode.json 2>/dev/null | head -c 400)" >> $L
done
touch $O/DONE
echo "$(date -u +%FT%TZ) LANE DONE" >> $L
