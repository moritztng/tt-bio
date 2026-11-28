#!/bin/bash
# opendde-v2-wc-sdpa: fold A/B of the trunk tri-att SDPA switches on one qb2 chip, stream protocol
# (perf/mol1/fair/run.py --stream), one tree for every arm: base = the served set, each ON = the same set with
# its switches exported (comma-separated NAME=VALUE, e.g. TT_BIO_TRIATT_PACK_GRID=1,TT_BIO_TRIATT_STREAMING=8).
# After opendde-v2-wc-skel's fold_ab.sh; these levers are env switches of tt_bio.triatt_sdpa, not TT_BIO_LEVERS names.
#   fold_ab.sh CARD SHA SIZE:INPUT ROUNDS WINDOW_S TAG ON [ON...]  -> ~/conf/opendde-v2/wc-sdpa/fab-<sha>-<tag>-<size>-c<card>/
# The arms run as a palindrome, base on1 .. onN onN .. on1 base (ABBA with one ON, arm label `on`), so a drift
# across the window cancels for every arm; ARMS="base on2 on1 base" overrides the order when the window is too
# short for the palindrome (the two base arms then bound the drift). Waits for its book.py window (add, never take) and the chip lock, never
# starts on a cardblocked chip, drops the booking at the end. Each arm logs the switches as its own interpreter
# reads them, so a flat result cannot be a lever that never switched on. An arm is one cold fold and ROUNDS warm
# ones back to back; its timeout is 1.5x its share of the window (the first arm also compiles the tree's kernels).
# AICLK per arm is in each arm's runs.jsonl: an arm with an in-fold median under 1200 is clock-starred.
set -u
C=$1 SHA=$2 SZ=${3%%:*} IN=${3#*:} R=$4 WIN=$5 TAG=$6; shift 6
ONS=("$@")
[ ${#ONS[@]} -ge 1 ] || { echo "need at least one ON"; exit 2; }
K=/home/ttuser/conf/opendde-v2; W=$K/wc-sdpa; O=$W/fab-$SHA-$TAG-$SZ-c$C; T=$W/tree-$SHA
PY=$K/ttbio-venv/bin/python; CK=$K/drop/opendde_v2_rc_bf16.pt; OWNER=opendde-v2-wc-sdpa-fold$SZ-c$C
BOOK="python3 $HOME/spd/feed/book.py"; NOTE="wc-sdpa tri-att SDPA $TAG stream fold A/B $SZ, one chip"
if [ ${#ONS[@]} -eq 1 ]; then SEQ=(base on on base); else
  SEQ=(base); for j in "${!ONS[@]}"; do SEQ+=("on$((j+1))"); done
  for ((j=${#ONS[@]}; j>=1; j--)); do SEQ+=("on$j"); done; SEQ+=(base)
fi
[ -n "${ARMS:-}" ] && read -r -a SEQ <<< "$ARMS"
ARM_TO=${ARM_TO:-$((WIN * 3 / (2 * ${#SEQ[@]})))}
export TT_BIO_OPENDDE_V2_CONFORMERS=$K/fair/ccd_table.npz
umask 077; mkdir -p "$O"; exec >> "$O/ab.log" 2>&1
[ -d "$T" ] || { echo "no tree $SHA"; exit 2; }
echo "wait $(date -u +%FT%TZ) pid $$ card $C sha $SHA size $SZ rounds $R tag $TAG arms ${SEQ[*]} on ${ONS[*]}"
trap '$BOOK rm $OWNER >/dev/null 2>&1' EXIT
L=$(ls /home/ttuser/spd_qb*_chip$C.lock 2>/dev/null | head -1)
[ -n "$L" ] && exec 9> "$(readlink -f "$L")"
while :; do
  [ -e "$O/STOP" ] && { echo "stopped"; exit 0; }
  NOW=$(date +%s)
  CUR=$(awk -v o="$OWNER" '$3==o {print $1; exit}' "$HOME/spd/feed/windows.tsv" 2>/dev/null)
  # Book once, then re-add only to pull forward onto a card that is already clear: a re-add while the leg ahead
  # overruns its booking would jump past the next booking instead.
  if [ -z "$CUR" ] || { [ "$NOW" -lt "$CUR" ] && ! $BOOK active $C --except $OWNER >/dev/null \
       && ! fuser /dev/tenstorrent/$C >/dev/null 2>&1; }; then
    START=$($BOOK add $OWNER $C $WIN --note "$NOTE" 2>/dev/null | tail -1 | awk '{print $1}')
  else
    START=$CUR
  fi
  [ -z "$START" ] && { sleep 30; continue; }
  if [ "$NOW" -ge "$START" ] && [ ! -e /home/ttuser/.coworker/state/cardblock-qb2-$C ] \
     && ! $BOOK active $C --except $OWNER >/dev/null && ! fuser /dev/tenstorrent/$C >/dev/null 2>&1 \
     && { [ -z "$L" ] || flock -n 9; }; then break; fi
  echo "$START" > "$O/start_epoch"; sleep 30
done
fw=$(cat /sys/class/tenstorrent/tenstorrent!$C/tt_fw_bundle_ver 2>/dev/null || echo unknown)
echo "start $(date -u +%FT%TZ) card $C fw $fw load $(cut -d' ' -f1-3 /proc/loadavg) aiclk $(cat /sys/class/tenstorrent/tenstorrent!$C/tt_aiclk 2>/dev/null)"
i=0
for arm in "${SEQ[@]}"; do
  i=$((i+1))
  [ -e "$O/STOP" ] && { echo "stopped before arm $i"; break; }
  (
    if [ "$arm" != base ]; then
      n=${arm#on}; IFS=, read -r -a ONV <<< "${ONS[$(( ${n:-1} - 1 ))]}"; export "${ONV[@]}"
    fi
    echo "arm $i $arm $(PYTHONPATH=$T timeout 120 $PY -c 'import tt_bio.triatt_sdpa as m; print("switches seed_srcb", m._SEED_SRCB, "subexp_split", m._SUBEXP_SPLIT, "streaming", m._STREAMING, "fast_read", m._FAST_READ, "pack_grid", m._PACK_GRID)' 2>/dev/null | tail -1) $(date -u +%FT%TZ)"
    cd $K/fairgpu/inputs/inputs && PYTHONPATH=$T TT_VISIBLE_DEVICES=$C TT_BIO_LEASE_CARDS=$C TT_BIO_LEASE_HOLDER=worker:opendde-v2-wc-sdpa \
      timeout $ARM_TO $PY $T/perf/mol1/fair/run.py --model opendde-v2 --input "$IN" --size "$SZ" --chips $C --part p300c \
      --firmware "$fw" --rounds $R --out "$O/a$i-$arm" --frozen-msa --checkpoint $CK --stream --arm normal \
      --work recycling_steps=10,sampling_steps=200,diffusion_samples=5 > "$O/a$i-$arm.log" 2>&1 9>&-
  )
  echo "rc $? arm $i $arm $(date -u +%FT%TZ)"
done
echo "end $(date -u +%FT%TZ)"; touch "$O/DONE"
