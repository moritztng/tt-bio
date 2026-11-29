#!/bin/bash
# opendde-v2-wc-skel: one lever's fold A/B on one qb2 chip, ABBA, stream protocol (perf/mol1/fair/run.py --stream), one
# tree for both arms: base = the served set, on = TT_BIO_LEVERS=normal+LEVER. After opendde-v2-wc-difn's fold_ab.sh; the
# card (0-2) is the one whose window starts first, picked once (mod3.sh says why).
#   fold_ab.sh SHA SIZE:INPUT ROUNDS WINDOW_S LEVER  -> ~/conf/opendde-v2/wc-skel/fab-<sha>-<lever>-<size>/
# Waits for its book.py window (add, never take) and the chip lock, never starts on a cardblocked chip, drops the
# booking at the end. AICLK per arm is in each arm's runs.jsonl: an arm with an in-fold median under 1200 is void.
set -u
SHA=$1 SZ=${2%%:*} IN=${2#*:} R=$3 WIN=$4 LEVER=$5
K=/home/ttuser/conf/opendde-v2; W=$K/wc-skel; O=$W/fab-$SHA-$LEVER-$SZ; T=$W/tree-$SHA
PY=$K/ttbio-venv/bin/python; CK=$K/drop/opendde_v2_rc_bf16.pt; OWNER=opendde-v2-wc-skel-fold$SZ
BOOK="python3 $HOME/spd/feed/book.py"; NOTE="wc-skel $LEVER stream ABBA $SZ, one chip"
export TT_BIO_OPENDDE_V2_CONFORMERS=$K/fair/ccd_table.npz
umask 077; mkdir -p "$O"; exec >> "$O/ab.log" 2>&1
[ -d "$T" ] || { mkdir -p "$T" && git --git-dir=/home/ttuser/conf-git/tt-bio-opendde-v2.git archive "$SHA" | tar -x -C "$T" && echo "$SHA" > "$T/.sha"; } || { echo "no tree $SHA"; exit 2; }
echo "wait $(date -u +%FT%TZ) pid $$ sha $SHA size $SZ rounds $R lever $LEVER"
book_span(){
  python3 -c 'import sys, time; sys.path.insert(0, "/home/ttuser/spd/feed"); import book
now = int(time.time())
for s, e, o, cs, _ in book.read(now):
    if o == sys.argv[1] and int(sys.argv[2]) in cs and e > now:
        print(s, e); break' "$OWNER" "$1" 2>/dev/null
}
C=
while :; do
  [ -e "$O/STOP" ] && { $BOOK rm $OWNER; echo "stopped"; exit 0; }
  if [ -z "$C" ]; then
    bst=
    for c in ${CARDS:-0 1 2 3}; do
      st=$($BOOK add $OWNER $c $WIN --note "$NOTE" 2>/dev/null | tail -1 | awk '{print $1}')
      [ -n "$st" ] && { [ -z "$bst" ] || [ "$st" -lt "$bst" ]; } && { C=$c; bst=$st; }
    done
    [ -z "$C" ] && { sleep 30; continue; }
    START=$($BOOK add $OWNER $C $WIN --note "$NOTE" 2>/dev/null | tail -1 | awk '{print $1}')
    echo "card $C picked, booked $(date -u -d @${START:-$bst} +%H:%MZ)"
  fi
  read -r START _END <<< "$(book_span "$C")"
  if [ -z "$START" ]; then
    START=$($BOOK add $OWNER $C $WIN --note "$NOTE" 2>/dev/null | tail -1 | awk '{print $1}')
    [ -z "$START" ] && { C=; sleep 30; continue; }
    echo "card $C re-booked $(date -u -d @$START +%H:%MZ)"
  fi
  NOW=$(date +%s)
  if [ "$START" -gt "$NOW" ] && [ ! -e /home/ttuser/.coworker/state/cardblock-qb2-$C ] \
     && ! $BOOK active $C --except $OWNER >/dev/null && ! fuser /dev/tenstorrent/$C >/dev/null 2>&1; then
    NXT=$($BOOK next $C --except $OWNER 2>/dev/null || echo 0)
    if [ -n "$NXT" ] && [ "$NXT" -ge "$((NOW + WIN))" ]; then
      START=$($BOOK add $OWNER $C $WIN --note "$NOTE" 2>/dev/null | tail -1 | awk '{print $1}')
      echo "card $C pulled to $(date -u -d @$START +%H:%MZ)"
    fi
  fi
  if [ "$(date +%s)" -ge "$START" ] && [ ! -e /home/ttuser/.coworker/state/cardblock-qb2-$C ] \
     && ! $BOOK active $C --except $OWNER >/dev/null && ! fuser /dev/tenstorrent/$C >/dev/null 2>&1; then break; fi
  echo "$START" > "$O/start_epoch"; sleep 15
done
L=$(readlink -f $(ls /home/ttuser/spd_qb*_chip$C.lock | head -1)); exec 9> "$L"
flock -w 900 9 || { echo "lock busy, abort $(date -u +%FT%TZ)"; $BOOK rm $OWNER; exit 75; }
fw=$(cat /sys/class/tenstorrent/tenstorrent!$C/tt_fw_bundle_ver 2>/dev/null || echo unknown)
echo "start $(date -u +%FT%TZ) card $C fw $fw"
i=0
for arm in base on on base; do
  i=$((i+1)); unset TT_BIO_LEVERS; [ $arm = on ] && export TT_BIO_LEVERS="normal+$LEVER"
  echo "arm $i $arm TT_BIO_LEVERS=${TT_BIO_LEVERS:-} $(date -u +%FT%TZ)"
  (cd $K/fairgpu/inputs/inputs && PYTHONPATH=$T TT_VISIBLE_DEVICES=$C TT_BIO_LEASE_CARDS=$C TT_BIO_LEASE_HOLDER=worker:opendde-v2-wc-skel \
    timeout ${ARM_TO:-2400} $PY $T/perf/mol1/fair/run.py --model opendde-v2 --input "$IN" --size "$SZ" --chips $C --part p300c \
    --firmware "$fw" --rounds $R --out "$O/a$i-$arm" --frozen-msa --checkpoint $CK --stream --arm normal \
    --work recycling_steps=10,sampling_steps=200,diffusion_samples=5 > "$O/a$i-$arm.log" 2>&1 9>&-)
  echo "rc $? arm $i $arm $(date -u +%FT%TZ)"
done
$BOOK rm $OWNER
echo "end $(date -u +%FT%TZ)"; touch "$O/DONE"
