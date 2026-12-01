#!/bin/bash
# opendde-v2-wc-rest512: one stream of tree SHA on one qb2 chip with thread stacks every 2 s (stacks/sitecustomize.py), to see
# where the host lane and the finisher sit while the next fold's trunk runs.
#   diag.sh CHIP SHA SIZE:INPUT ROUNDS WINDOW_S  -> ~/conf/opendde-v2/wc-rest512/diag-<sha>-c<chip>-<size>/
# Waits for its book.py window and the chip lock, never starts on a cardblocked chip, drops the booking at the end.
set -u
C=$1 SHA=$2 SZ=${3%%:*} IN=${3#*:} R=$4 WIN=$5
K=/home/ttuser/conf/opendde-v2; W=$K/wc-rest512; O=$W/diag-$SHA-c$C-$SZ; M=$W/src-$SHA
PY=$K/ttbio-venv/bin/python; CK=$K/drop/opendde_v2_rc_bf16.pt; OWNER=opendde-v2-wc-rest512
export TT_BIO_OPENDDE_V2_CONFORMERS=$K/fair/ccd_table.npz
mkdir -p "$O"; exec >> "$O/diag.log" 2>&1
[ -d "$M" ] || { mkdir -p "$M" && git --git-dir=/home/ttuser/conf-git/tt-bio-opendde-v2.git archive "$SHA" | tar -x -C "$M" && echo "$SHA" > "$M/.sha"; } || { echo "no tree $SHA"; exit 2; }
echo "wait $(date -u +%FT%TZ) chip $C sha $SHA size $SZ rounds $R pid $$"
while :; do
  [ -e "$O/STOP" ] && { python3 ~/spd/feed/book.py rm $OWNER; echo "stopped"; exit 0; }
  set -- $(python3 ~/spd/feed/book.py add $OWNER $C $WIN --note "wc-rest512 confidence_later thread-stack diagnosis $SZ, one chip" | tail -1)
  START=${1:-0}; NOW=$(date +%s)
  if [ "$START" -gt 0 ] && [ "$NOW" -ge "$START" ] && [ ! -e /home/ttuser/.coworker/state/cardblock-qb2-$C ]; then break; fi
  echo "$START" > "$O/start_epoch"; sleep 60
done
L=$(readlink -f $(ls /home/ttuser/spd_qb*_chip$C.lock | head -1)); exec 9> "$L"
flock -w 600 9 || { echo "lock busy, abort $(date -u +%FT%TZ)"; python3 ~/spd/feed/book.py rm $OWNER; exit 75; }
fw=$(cat /sys/class/tenstorrent/tenstorrent!$C/tt_fw_bundle_ver 2>/dev/null || echo unknown)
echo "start $(date -u +%FT%TZ) epoch $(date +%s) fw $fw load $(cut -d' ' -f1-3 /proc/loadavg)"
(cd $K/fairgpu/inputs/inputs && PYTHONPATH=$M:$W/stacks REST512_STACKS=$O TT_VISIBLE_DEVICES=$C TT_BIO_LEASE_CARDS=$C TT_BIO_LEASE_HOLDER=worker:$OWNER \
  timeout $((WIN - 30)) $PY $M/perf/mol1/fair/run.py --model opendde-v2 --input "$IN" --size "$SZ" --chips $C --part p300c \
  --firmware "$fw" --rounds $R --out "$O/run" --frozen-msa --checkpoint $CK --stream --arm normal \
  --work recycling_steps=10,sampling_steps=200,diffusion_samples=5 > "$O/run.log" 2>&1 9>&-)
echo "rc $? $(date -u +%FT%TZ)"
python3 ~/spd/feed/book.py rm $OWNER
echo "end $(date -u +%FT%TZ)"; touch "$O/DONE"
