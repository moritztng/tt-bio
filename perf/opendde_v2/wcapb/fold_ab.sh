#!/bin/bash
# apb lever fold A/B on one qb2 chip, wc-idle's harness (perf/opendde-v2/idle/run.sh + split.py, staged into the same
# tree from conf wk/opendde-v2-wc-idle): one process per arm, cold + warm timed folds, AICLK in-fold, coords sha256 per
# seed. Arm "on" = TT_BIO_LEVERS=normal+LEVER, "base" = the model's normal set. Books CHIP via book.py add (never take).
# usage: fold_ab.sh CHIP OUT LEVER "SIZE:INPUT:ARMS ..."  e.g. "256:k256_5sak.json:base,on,on,base"
# BASE_LEVERS (optional): the base arm's TT_BIO_LEVERS when LEVER is already in normal, e.g. "normal-dit_q128".
# GATE="cmd" (optional) runs once the window opens; non-zero drops the booking and runs nothing.
set -u
CHIP=$1; OUT=$2; LEVER=$3; SPECS=$4; OWNER=${FOLD_OWNER:-fleet-opendde-v2-wc-apb-fold}; B=$HOME/spd/feed/book.py
TREE=$(cd "$(dirname "$0")/../../.." && pwd)
case $CHIP in 0|2) ;; *) echo "chip $CHIP refused (1 sags under load, 3 is the faulty board)" >&2; exit 2;; esac
[ -x "$TREE/perf/opendde-v2/idle/run.sh" ] || { echo "stage perf/opendde-v2/idle from wk/opendde-v2-wc-idle into $TREE" >&2; exit 2; }
umask 077; mkdir -p "$OUT"
say(){ echo "$(date -u +%FT%TZ) $*" >> "$OUT/run.log"; }
for i in $(seq 1 900); do
  read S E < <(python3 $B add $OWNER $CHIP ${BOOK_S:-3600} --note "${FOLD_NOTE:-opendde-v2-wc-apb} $LEVER fold A/B")
  [ "$S" -le "$(date +%s)" ] && ! fuser /dev/tenstorrent/$CHIP >/dev/null 2>&1 && break
  sleep 60
done
say "window chip $CHIP tree $(cat "$TREE/.sha") lever $LEVER"
if [ -n "${GATE:-}" ]; then
  g=$(bash -c "$GATE" 2>&1); rc=$?; say "gate rc=$rc $g"
  [ $rc -eq 0 ] || { python3 $B rm $OWNER >/dev/null; say "DONE (gate closed)"; exit 0; }
fi
export TT_BIO_LEASE_HOLDER=${LEASE_HOLDER:-worker:opendde-v2-wc-apb}
for spec in $SPECS; do
  S=${spec%%:*}; r=${spec#*:}; J=${r%%:*}; ARMS=${r#*:}; i=0
  for arm in ${ARMS//,/ }; do
    i=$((i+1)); R=$OUT/$S-$i-$arm
    if [ $arm = on ]; then export TT_BIO_LEVERS="normal+$LEVER"
    elif [ -n "${BASE_LEVERS:-}" ]; then export TT_BIO_LEVERS=$BASE_LEVERS; else unset TT_BIO_LEVERS; fi
    W=${WARM:-2}; [ "$S" -ge 1024 ] && W=${WARM1024:-1}
    say "$S $i $arm start"
    WARM_OVERRIDE=$W PROBE=0 bash "$TREE/perf/opendde-v2/idle/run.sh" "$CHIP" "$R" "$S:$J" >> "$OUT/run.log" 2>&1
    say "$S $i $arm rc=$?"
  done
done
python3 $B rm $OWNER >/dev/null; say DONE
