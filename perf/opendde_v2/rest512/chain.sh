#!/bin/bash
# opendde-v2-wc-rest512: the reads owed after the GIL-free download fix, in one booking on one qb2 chip.
#   1. stream of ON with thread stacks and lane timing: does each fold's finish land with its fold?
#   2. stream of ZP (zpass tree + the fix) with triatt_sdpa_tail on: same question for zpass's late finish
#   3. only if 1 passes: stream ABBA of BASE vs ON (base on on base)
#   chain.sh CHIP ON ZP BASE SIZE:INPUT WINDOW_S [MAX_LATE_S]  ->  (ZP "-" skips read 2; read 3 runs when read 1 is
#   at most MAX_LATE_S late, default 5) ~/conf/opendde-v2/wc-rest512/chain-<on>-c<chip>-<size>/
# Waits for its book.py window and the chip lock, never starts on a cardblocked chip, drops the booking at the end.
set -u
C=$1 ON=$2 ZP=$3 BASE=$4 SZ=${5%%:*} IN=${5#*:} WIN=$6 MAXLATE=${7:-5}
K=/home/ttuser/conf/opendde-v2; W=$K/wc-rest512; O=$W/chain-$ON-c$C-$SZ
PY=$K/ttbio-venv/bin/python; CK=$K/drop/opendde_v2_rc_bf16.pt; OWNER=opendde-v2-wc-rest512
export TT_BIO_OPENDDE_V2_CONFORMERS=$K/fair/ccd_table.npz
mkdir -p "$O"; exec >> "$O/chain.log" 2>&1
for s in $ON ${ZP#-} $BASE; do
  [ -d "$W/src-$s" ] || { mkdir -p "$W/src-$s" && git --git-dir=/home/ttuser/conf-git/tt-bio-opendde-v2.git archive "$s" | tar -x -C "$W/src-$s" && echo "$s" > "$W/src-$s/.sha"; } || { echo "no tree $s"; exit 2; }
done
HOOK=$W/src-$ON/perf/opendde_v2/rest512/stacks
echo "wait $(date -u +%FT%TZ) chip $C on $ON zp $ZP base $BASE size $SZ pid $$"
while :; do
  [ -e "$O/STOP" ] && { python3 ~/spd/feed/book.py rm $OWNER; echo "stopped"; exit 0; }
  set -- $(python3 ~/spd/feed/book.py add $OWNER $C $WIN --note "wc-rest512 finish-lands-with-fold read + zpass tree + stream ABBA $SZ, one chip" | tail -1)
  START=${1:-0}; NOW=$(date +%s)
  if [ "$START" -gt 0 ] && [ "$NOW" -ge "$START" ] && [ ! -e /home/ttuser/.coworker/state/cardblock-qb2-$C ]; then break; fi
  echo "$START" > "$O/start_epoch"; sleep 60
done
L=$(readlink -f $(ls /home/ttuser/spd_qb*_chip$C.lock | head -1)); exec 9> "$L"
flock -w 900 9 || { echo "lock busy, abort $(date -u +%FT%TZ)"; python3 ~/spd/feed/book.py rm $OWNER; exit 75; }
fw=$(cat /sys/class/tenstorrent/tenstorrent!$C/tt_fw_bundle_ver 2>/dev/null || echo unknown)
echo "start $(date -u +%FT%TZ) fw $fw load $(cut -d' ' -f1-3 /proc/loadavg)"
stream() {  # NAME TREE ROUNDS [extra PYTHONPATH]
  local M=$W/src-$2 D=$O/$1; mkdir -p "$D"
  echo "run $1 tree $2 levers '${TT_BIO_LEVERS:-}' $(date -u +%FT%TZ) load $(cut -d' ' -f1 /proc/loadavg)"
  (cd $K/fairgpu/inputs/inputs && PYTHONPATH=$M${4:+:$4} REST512_STACKS=$D TT_VISIBLE_DEVICES=$C TT_BIO_LEASE_CARDS=$C TT_BIO_LEASE_HOLDER=worker:$OWNER \
    timeout 600 $PY $M/perf/mol1/fair/run.py --model opendde-v2 --input "$IN" --size "$SZ" --chips $C --part p300c \
    --firmware "$fw" --rounds $3 --out "$D/run" --frozen-msa --checkpoint $CK --stream --arm normal \
    --work recycling_steps=10,sampling_steps=200,diffusion_samples=5 > "$D/run.log" 2>&1 9>&-)
  echo "rc $? $1 $(date -u +%FT%TZ)"
}
late() {  # worst seconds between a fold's end and its finish landing, last fold of the stream excluded
  python3 - "$O/$1/run/runs.jsonl" <<'PY'
import json, sys
w = [json.loads(l) for l in open(sys.argv[1])]
w = [r for r in w if r.get("kind") == "warm"][-1]
p = w["per_chip"]; fold = w["wall_s"]
print(round(max(x["wall_s"] for x in p[:-1]) - fold, 2))
PY
}
stream diag $ON 4 "$HOOK"
LATE=$(late diag); echo "diag finish late by ${LATE:-unread} s"
if [ "$ZP" != - ]; then
  TT_BIO_LEVERS=normal+triatt_sdpa_tail stream zp $ZP 4 "$HOOK"
  echo "zp finish late by $(late zp) s"
fi
if python3 -c "import sys; sys.exit(0 if float('${LATE:-999}') <= $MAXLATE else 1)"; then
  i=0
  for arm in base on on base; do
    i=$((i+1)); T=$ON; [ $arm = base ] && T=$BASE
    stream a$i-$arm $T 4
  done
else
  echo "finish still late: no ABBA"
fi
python3 ~/spd/feed/book.py rm $OWNER
echo "end $(date -u +%FT%TZ)"; touch "$O/DONE"
