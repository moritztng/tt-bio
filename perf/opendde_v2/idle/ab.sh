#!/bin/bash
# Lever A/B on one qb2 chip through split.py (one process per arm: cold + WARM timed + PROBE folds, AICLK in-fold,
# coords sha256 per seed). Arm "on" adds LEVER to the model's normal set (TT_BIO_LEVERS=normal+LEVER), "base" runs it.
# usage: ab.sh CHIP OUT LEVER "SIZE:INPUT:ARMS ..."   e.g. "256:k256_5sak.json:base,on 1024:k1024_7wux.json:base,on,on,base"
# Books CHIP via book.py (add, never take) and waits for the window.
set -u
CHIP=$1; OUT=$2; LEVER=$3; SPECS=$4; OWNER=fleet-opendde-v2-wc-idle; B=$HOME/spd/feed/book.py
TREE=$(cd "$(dirname "$0")/../../.." && pwd)
[ "$CHIP" = 3 ] && { echo "card 3 is the faulty 380F board" >&2; exit 2; }
umask 077; mkdir -p "$OUT"
say(){ echo "$(date -u +%FT%TZ) $*" >> "$OUT/run.log"; }
for i in $(seq 1 900); do
  read S E < <(python3 $B add $OWNER $CHIP ${BOOK_S:-4200} --note "opendde-v2-wc-idle $LEVER fold A/B")
  [ "$S" -le "$(date +%s)" ] && ! fuser /dev/tenstorrent/$CHIP >/dev/null 2>&1 && break
  sleep 60
done
say "window chip $CHIP tree $(cat "$TREE/.sha") lever $LEVER"
for spec in $SPECS; do
  S=${spec%%:*}; r=${spec#*:}; J=${r%%:*}; ARMS=${r#*:}; i=0
  for arm in ${ARMS//,/ }; do
    i=$((i+1)); R=$OUT/$S-$i-$arm
    if [ $arm = on ]; then export TT_BIO_LEVERS="normal+$LEVER"; else unset TT_BIO_LEVERS; fi
    W=${WARM:-2}; [ "$S" -ge 1024 ] && W=${WARM1024:-1}
    say "$S $i $arm start"
    PY=${PY:-$HOME/conf/opendde-v2/ttbio-venv/bin/python} WARM_OVERRIDE=$W PROBE=${PROBE:-0} \
      bash "$TREE/perf/opendde-v2/idle/run.sh" "$CHIP" "$R" "$S:$J" >> "$OUT/run.log" 2>&1
    say "$S $i $arm rc=$?"
  done
done
python3 $B rm $OWNER >/dev/null; say DONE
