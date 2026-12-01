#!/bin/bash
# The DiT SDPA stage probe on one qb2 chip: unit.sh CARD OUT [N ...]. Books CARD through book.py add (never take),
# waits for the window and the card to be free, runs sdpa_stage.py from this script's tree, drops the booking.
# "unit rc" = done. Launch detached (setsid nohup); the waiter gives up after WAIT_MAX seconds.
set -u
C=$1; OUT=$2; shift 2; T=$(cd "$(dirname "$0")/../../.." && pwd)
PY=$HOME/tt-bio-dev/env/bin/python; METAL=$HOME/tt-metal-b2z
B="python3 $HOME/spd/feed/book.py"; O_=${OWNER:-opendde-v2-wc-difn}
mkdir -p "$OUT"; exec >> "$OUT/run.log" 2>&1
echo "waiter pid $$ card $C tree $(cat $T/.sha 2>/dev/null) $(date -u +%FT%TZ)"
busy() { $B active $C --except $O_ >/dev/null || fuser /dev/tenstorrent/$C >/dev/null 2>&1; }
t0=$(date -u +%s)
while :; do
  s=$($B add $O_ $C ${DUR:-1560} --note "${NOTE:-wc-difn DiT SDPA stage probe (mask-add cost, dit_mask_dest f64 + ms)}" | cut -d' ' -f1)
  [ -n "$s" ] || { echo "book.py add failed"; exit 2; }
  [ $(date -u +%s) -ge $s ] && ! busy && break
  [ $(( $(date -u +%s) - t0 )) -ge ${WAIT_MAX:-28800} ] && { echo "gave up waiting"; $B rm $O_; exit 3; }
  echo "wait card $C $(date -u +%FT%TZ): booking $(date -u -d @$s +%FT%TZ)"; sleep 30
done
echo "start $(date -u +%FT%TZ)"
L=$(readlink -f $(ls /home/ttuser/spd_qb*_chip$C.lock | head -1)); exec 9> "$L"
flock -w 300 9 || { echo "lock busy $(date -u +%FT%TZ)"; $B rm $O_; exit 75; }
( export TT_VISIBLE_DEVICES=$C TT_BIO_LEASE_CARDS=$C TT_BIO_LEASE_HOLDER=worker:$O_
  export TT_METAL_HOME=$METAL PYTHONPATH=$T:$METAL/ttnn:$METAL/tools:$METAL
  export LD_LIBRARY_PATH=$METAL/build_Release/lib TT_METAL_CACHE=$OUT/cache XDG_CACHE_HOME=$OUT/xdg
  cd "$OUT" && timeout -s INT ${TMO:-1440} $PY "$T/perf/opendde_v2/difn/${PROBE_SCRIPT:-sdpa_stage.py}" "$OUT/${PROBE_OUT:-stage.jsonl}" "$@" 9>&-
  rc=$?
  if [ -n "${EXTRA_PROBE:-}" ]; then
    timeout -s INT ${EXTRA_TMO:-300} $PY "$T/perf/opendde_v2/difn/$EXTRA_PROBE" "$OUT/${EXTRA_OUT:-extra.jsonl}" "$@" 9>&-
    erc=$?
    echo "extra_probe rc=$erc $(date -u +%FT%TZ)"
    [ $rc -eq 0 ] && rc=$erc
  fi
  exit $rc )
echo "unit rc=$? $(date -u +%FT%TZ)"
$B rm $O_
