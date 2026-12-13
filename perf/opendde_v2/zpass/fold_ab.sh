#!/bin/bash
# Stream-protocol fold ABBA for triatt_sdpa_tail on one qb2 chip (perf/mol1/fair/run.py --stream).
# One tree for both arms: base = normal, on = TT_BIO_LEVERS=normal+triatt_sdpa_tail.
# Usage: fold_ab.sh CHIP TREE SIZE:INPUT ROUNDS WINDOW_S [OWNER]
set -u
C=$1 T=$2 SZ=${3%%:*} IN=${3#*:} R=$4 WIN=$5 OWNER=${6:-opendde-v2-wc-zpass-fold}
K=/home/ttuser/conf/opendde-v2; W=$K/wc-zpass
SHA=$(basename "$T" | sed 's/^tree-//')
O=${OUT_DIR:-$W/fab-$SHA-c$C-$SZ}
PY=$K/ttbio-venv/bin/python; CK=$K/drop/opendde_v2_rc_bf16.pt
export TT_BIO_OPENDDE_V2_CONFORMERS=$K/fair/ccd_table.npz
mkdir -p "$O"; exec >> "$O/ab.log" 2>&1
echo "wait $(date -u +%FT%TZ) pid $$ chip $C sha $SHA size $SZ rounds $R owner $OWNER"
while :; do
  [ -e "$O/STOP" ] && { python3 ~/spd/feed/book.py rm "$OWNER" >/dev/null 2>&1; echo "stopped"; exit 0; }
  set -- $(python3 ~/spd/feed/book.py add "$OWNER" "$C" "$WIN" --note "wc-zpass triatt_sdpa_tail stream ABBA $SZ, one chip" | tail -1)
  START=${1:-0}; NOW=$(date +%s)
  if [ "$START" -gt 0 ] && [ "$NOW" -ge "$START" ] && [ ! -e "/home/ttuser/.coworker/state/cardblock-qb2-$C" ]; then break; fi
  echo "$START" > "$O/start_epoch"; sleep 30
done
L=$(readlink -f $(ls /home/ttuser/spd_qb*_chip$C.lock | head -1)); exec 9> "$L"
flock -w 900 9 || { echo "lock busy, abort $(date -u +%FT%TZ)"; python3 ~/spd/feed/book.py rm "$OWNER" >/dev/null 2>&1; exit 75; }
fw=$(cat /sys/class/tenstorrent/tenstorrent!$C/tt_fw_bundle_ver 2>/dev/null || echo unknown)
echo "start $(date -u +%FT%TZ) fw $fw load=$(cut -d' ' -f1-3 /proc/loadavg)"
i=0
for arm in base on on base; do
  i=$((i+1)); unset TT_BIO_LEVERS; [ "$arm" = on ] && export TT_BIO_LEVERS="normal+triatt_sdpa_tail"
  echo "arm $i $arm TT_BIO_LEVERS=${TT_BIO_LEVERS:-} $(date -u +%FT%TZ)"
  (cd "$K/fairgpu/inputs/inputs" && PYTHONPATH="$T" TT_VISIBLE_DEVICES="$C" TT_BIO_LEASE_CARDS="$C" TT_BIO_LEASE_HOLDER="worker:opendde-v2-wc-zpass" \
    timeout "${ARM_TO:-2400}" "$PY" "$T/perf/mol1/fair/run.py" --model opendde-v2 --input "$IN" --size "$SZ" --chips "$C" --part p300c \
    --firmware "$fw" --rounds "$R" --out "$O/a$i-$arm" --frozen-msa --checkpoint "$CK" --stream --arm normal \
    --work recycling_steps=10,sampling_steps=200,diffusion_samples=5 > "$O/a$i-$arm.log" 2>&1 9>&-)
  echo "rc $? arm $i $arm $(date -u +%FT%TZ)"
done
python3 ~/spd/feed/book.py rm "$OWNER" >/dev/null 2>&1
echo "end $(date -u +%FT%TZ)"; touch "$O/DONE"
