#!/bin/bash
# opendde-v2-wc-sdpa: fold A/B of the trunk tri-att SDPA switches on one qb2 chip, ABBA, stream protocol
# (perf/mol1/fair/run.py --stream), one tree for both arms: base = the served set, on = the same set with the
# switches in ON exported (comma-separated NAME=VALUE, e.g. TT_BIO_TRIATT_SEED_SRCB=1,TT_BIO_TRIATT_SUBEXP_SPLIT=2).
# After opendde-v2-wc-skel's fold_ab.sh; these levers are env switches of tt_bio.triatt_sdpa, not TT_BIO_LEVERS names.
#   fold_ab.sh CARD SHA SIZE:INPUT ROUNDS WINDOW_S TAG ON  -> ~/conf/opendde-v2/wc-sdpa/fab-<sha>-<tag>-<size>-c<card>/
# Waits for its book.py window (add, never take) and the chip lock, never starts on a cardblocked chip, drops the
# booking at the end. Each arm logs the switches as its own interpreter reads them, so a flat result cannot be a
# lever that never switched on. An arm is one cold fold and ROUNDS warm ones back to back; its timeout is 3/8 of
# the window (the first arm also compiles the tree's kernels). AICLK per arm is in each arm's runs.jsonl: an arm
# with an in-fold median under 1200 is void. The booking owner carries the card, so one size can wait on two chips.
set -u
C=$1 SHA=$2 SZ=${3%%:*} IN=${3#*:} R=$4 WIN=$5 TAG=$6 ON=$7
K=/home/ttuser/conf/opendde-v2; W=$K/wc-sdpa; O=$W/fab-$SHA-$TAG-$SZ-c$C; T=$W/tree-$SHA
PY=$K/ttbio-venv/bin/python; CK=$K/drop/opendde_v2_rc_bf16.pt; OWNER=opendde-v2-wc-sdpa-fold$SZ-c$C
BOOK="python3 $HOME/spd/feed/book.py"; NOTE="wc-sdpa tri-att SDPA $TAG stream ABBA $SZ, one chip"
IFS=, read -r -a ONV <<< "$ON"
export TT_BIO_OPENDDE_V2_CONFORMERS=$K/fair/ccd_table.npz
umask 077; mkdir -p "$O"; exec >> "$O/ab.log" 2>&1
[ -d "$T" ] || { echo "no tree $SHA"; exit 2; }
echo "wait $(date -u +%FT%TZ) pid $$ card $C sha $SHA size $SZ rounds $R tag $TAG on $ON"
while :; do
  [ -e "$O/STOP" ] && { $BOOK rm $OWNER; echo "stopped"; exit 0; }
  START=$($BOOK add $OWNER $C $WIN --note "$NOTE" 2>/dev/null | tail -1 | awk '{print $1}')
  [ -z "$START" ] && { sleep 60; continue; }
  if [ "$(date +%s)" -ge "$START" ] && [ ! -e /home/ttuser/.coworker/state/cardblock-qb2-$C ] \
     && ! $BOOK active $C --except $OWNER >/dev/null && ! fuser /dev/tenstorrent/$C >/dev/null 2>&1; then break; fi
  echo "$START" > "$O/start_epoch"; sleep 60
done
L=$(ls /home/ttuser/spd_qb*_chip$C.lock 2>/dev/null | head -1)
if [ -n "$L" ]; then
  exec 9> "$(readlink -f "$L")"
  flock -w 900 9 || { echo "lock busy, abort $(date -u +%FT%TZ)"; $BOOK rm $OWNER; exit 75; }
fi
fw=$(cat /sys/class/tenstorrent/tenstorrent!$C/tt_fw_bundle_ver 2>/dev/null || echo unknown)
echo "start $(date -u +%FT%TZ) card $C fw $fw"
i=0
for arm in base on on base; do
  i=$((i+1))
  (
    [ $arm = on ] && export "${ONV[@]}"
    echo "arm $i $arm $(PYTHONPATH=$T timeout 120 $PY -c 'import tt_bio.triatt_sdpa as m; print("switches seed_srcb", m._SEED_SRCB, "subexp_split", m._SUBEXP_SPLIT, "streaming", m._STREAMING, "fast_read", m._FAST_READ)' 2>/dev/null | tail -1) $(date -u +%FT%TZ)"
    cd $K/fairgpu/inputs/inputs && PYTHONPATH=$T TT_VISIBLE_DEVICES=$C TT_BIO_LEASE_CARDS=$C TT_BIO_LEASE_HOLDER=worker:opendde-v2-wc-sdpa \
      timeout ${ARM_TO:-$((WIN * 3 / 8))} $PY $T/perf/mol1/fair/run.py --model opendde-v2 --input "$IN" --size "$SZ" --chips $C --part p300c \
      --firmware "$fw" --rounds $R --out "$O/a$i-$arm" --frozen-msa --checkpoint $CK --stream --arm normal \
      --work recycling_steps=10,sampling_steps=200,diffusion_samples=5 > "$O/a$i-$arm.log" 2>&1 9>&-
  )
  echo "rc $? arm $i $arm $(date -u +%FT%TZ)"
done
$BOOK rm $OWNER
echo "end $(date -u +%FT%TZ)"; touch "$O/DONE"
