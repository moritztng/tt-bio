#!/bin/bash
# One DiT lever's fold A/B (dit_mask_bf16, dit_mask_dest) on one qb2 chip, ABBA, stream protocol (perf/mol1/fair/run.py --stream), one tree for both
# arms: base = the served set, on = TT_BIO_LEVERS=normal+LEVER. After opendde-v2-wc-wall's ab.sh.
#   fold_ab.sh CHIP SHA SIZE:INPUT ROUNDS WINDOW_S [LEVER]  -> ~/conf/opendde-v2/wc-difn/fab-<sha>-c<chip>-<size>/
# Another row sets OWNER (its booking and lease name) and WDIR (its directory under ~/conf/opendde-v2).
# Waits for its book.py window (add, never take) and the chip lock, never starts on a cardblocked chip, drops the
# booking at the end. AICLK per arm is in each arm's runs.jsonl: an arm with an in-fold median under 1200 is void.
set -u
C=$1 SHA=$2 SZ=${3%%:*} IN=${3#*:} R=$4 WIN=$5 LEVER=${6:-dit_mask_dest}
K=/home/ttuser/conf/opendde-v2; W=$K/${WDIR:-wc-difn}; O=$W/fab-$SHA${TAG:+-$TAG}-c$C-$SZ; T=$W/tree-$SHA
PY=$K/ttbio-venv/bin/python; CK=$K/drop/opendde_v2_rc_bf16.pt; OWNER=${OWNER:-opendde-v2-wc-difn}   # one booking an owner: a second size waiting at once names its own
export TT_BIO_OPENDDE_V2_CONFORMERS=$K/fair/ccd_table.npz
mkdir -p "$O"; exec >> "$O/ab.log" 2>&1
[ -d "$T" ] || { mkdir -p "$T" && git --git-dir=/home/ttuser/conf-git/tt-bio-opendde-v2.git archive "$SHA" | tar -x -C "$T" && echo "$SHA" > "$T/.sha"; } || { echo "no tree $SHA"; exit 2; }
echo "wait $(date -u +%FT%TZ) pid $$ chip $C sha $SHA size $SZ rounds $R lever $LEVER"
while :; do
  [ -e "$O/STOP" ] && { python3 ~/spd/feed/book.py rm $OWNER; echo "stopped"; exit 0; }
  set -- $(python3 ~/spd/feed/book.py add $OWNER $C $WIN --note "${WDIR:-wc-difn} $LEVER stream ABBA $SZ, one chip" | tail -1)
  START=${1:-0}; NOW=$(date +%s)
  if [ "$START" -gt 0 ] && [ "$NOW" -ge "$START" ] && [ ! -e /home/ttuser/.coworker/state/cardblock-qb2-$C ]; then break; fi
  echo "$START" > "$O/start_epoch"; sleep 60
done
L=$(readlink -f $(ls /home/ttuser/spd_qb*_chip$C.lock | head -1)); exec 9> "$L"
flock -w 900 9 || { echo "lock busy, abort $(date -u +%FT%TZ)"; python3 ~/spd/feed/book.py rm $OWNER; exit 75; }
fw=$(cat /sys/class/tenstorrent/tenstorrent!$C/tt_fw_bundle_ver 2>/dev/null || echo unknown)
echo "start $(date -u +%FT%TZ) fw $fw"
i=0
for arm in base on on base; do
  i=$((i+1)); unset TT_BIO_LEVERS; [ $arm = on ] && export TT_BIO_LEVERS="normal+$LEVER"
  echo "arm $i $arm TT_BIO_LEVERS=${TT_BIO_LEVERS:-} $(date -u +%FT%TZ)"
  (cd $K/fairgpu/inputs/inputs && PYTHONPATH=$T TT_VISIBLE_DEVICES=$C TT_BIO_LEASE_CARDS=$C TT_BIO_LEASE_HOLDER=worker:$OWNER \
    timeout ${ARM_TO:-2400} $PY $T/perf/mol1/fair/run.py --model opendde-v2 --input "$IN" --size "$SZ" --chips $C --part p300c \
    --firmware "$fw" --rounds $R --out "$O/a$i-$arm" --frozen-msa --checkpoint $CK --stream --arm normal \
    --work recycling_steps=10,sampling_steps=200,diffusion_samples=5 > "$O/a$i-$arm.log" 2>&1 9>&-)
  echo "rc $? arm $i $arm $(date -u +%FT%TZ)"
done
python3 ~/spd/feed/book.py rm $OWNER
echo "end $(date -u +%FT%TZ)"; touch "$O/DONE"
