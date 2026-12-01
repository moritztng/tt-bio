#!/bin/bash
# dit_gres BH unit: unit.sh CARD OUT [unit.py args]. Books CARD through book.py add (never take), waits for the window
# and the card to be free, runs perf/opendde_v2/wcdres/unit.py from this script's tree, drops the booking. "unit rc" = done.
set -u
C=$1; OUT=$2; shift 2; T=$(cd "$(dirname "$0")/../../.." && pwd)
PY=$HOME/tt-bio-dev/env/bin/python; METAL=$HOME/tt-metal-b2z
B="python3 $HOME/spd/feed/book.py"; O_=fleet-opendde-v2-wc-dres-u$C
mkdir -p "$OUT"; exec >> "$OUT/run.log" 2>&1
echo "waiter pid $$ card $C tree $(git -C $T rev-parse --short HEAD) $(date -u +%FT%TZ)"
busy() { $B active $C --except $O_ >/dev/null || fuser /dev/tenstorrent/$C >/dev/null 2>&1; }
while :; do
  s=$($B add $O_ $C ${DUR:-1800} --note "wc-dres dit_gres BH unit (f64 + module ms)" | cut -d' ' -f1)
  [ -n "$s" ] || { echo "book.py add failed"; exit 2; }
  [ $(date -u +%s) -ge $s ] && ! busy && break
  echo "wait card $C $(date -u +%FT%TZ): booking $(date -u -d @$s +%FT%TZ)"; sleep 60
done
echo "start $(date -u +%FT%TZ)"
( export TT_VISIBLE_DEVICES=$C TT_BIO_LEASE_CARDS=$C TT_BIO_LEASE_HOLDER=worker:opendde-v2-wc-dres
  export TT_METAL_HOME=$METAL PYTHONPATH=$T:$METAL/ttnn:$METAL/tools:$METAL
  export LD_LIBRARY_PATH=$METAL/build_Release/lib TT_METAL_CACHE=$OUT/cache XDG_CACHE_HOME=$OUT/xdg
  cd "$OUT" && timeout -s INT ${TMO:-1500} $PY "$T/perf/opendde_v2/wcdres/unit.py" --out "$OUT/unit.jsonl" "$@" )
echo "unit rc=$? $(date -u +%FT%TZ)"
$B rm $O_
