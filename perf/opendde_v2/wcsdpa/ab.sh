#!/bin/bash
# opendde-v2-wc-sdpa: module A/B of the trunk tri-att SDPA (ab.py) on one qb2 chip, OpenDDE v2 venv (stock ttnn, no profiler).
# usage: ab.sh CARD TREE TIMEOUT TAG [ab.py args], the tree at ~/conf/opendde-v2/wc-sdpa/tree-TREE.
# book.py add, never take: grade lanes and re-times outrank us. The booking is dropped when the run ends.
set -u
C=$1; SHA=$2; TO=$3; TAG=$4; shift 4; OWNER=opendde-v2-wc-sdpa-c$C; BOOK="python3 $HOME/spd/feed/book.py"
D=$HOME/conf/opendde-v2/wc-sdpa; T=$D/tree-$SHA; OUT=$D/ab-$SHA-$TAG-c$C
PY=$HOME/conf/opendde-v2/ttbio-venv/bin/python
umask 077; mkdir -p "$OUT"; say(){ echo "$(date -u +%FT%TZ) $*" >> "$OUT/run.log"; }
say "waiter pid $$ card $C sha $SHA args $*"
# a release leg holds the chip lock across its whole leg and may overrun its booking: wait it out, never give up
exec 8> "$HOME/spd_qb2_chip$C.lock"
while :; do
  st=$($BOOK add $OWNER $C $((TO+120)) --note "wc-sdpa tri-att SDPA module A/B $SHA $TAG, one chip" | awk '{print $1}')
  [ -n "$st" ] && [ "$st" -le "$(date +%s)" ] && ! $BOOK active $C --except $OWNER >/dev/null \
    && ! fuser /dev/tenstorrent/$C >/dev/null 2>&1 && flock -n 8 && break
  sleep 20
done
export TT_VISIBLE_DEVICES=$C TT_BIO_LEASE_CARDS=$C TT_BIO_LEASE_HOLDER=worker:opendde-v2-wc-sdpa
say "start load $(cut -d' ' -f1-3 /proc/loadavg) aiclk $(cat /sys/class/tenstorrent/tenstorrent!$C/tt_aiclk 2>/dev/null)"
T0=$(date +%s)
( export PYTHONPATH=$T TT_METAL_LOGS_PATH=$OUT/tt-logs TT_METAL_CACHE=$OUT/cache XDG_CACHE_HOME=$OUT/xdg
  cd "$OUT" && timeout -s TERM $TO timeout -s INT $((TO-30)) $PY $T/perf/opendde_v2/wcsdpa/ab.py "$OUT" "$@" ) > "$OUT/ab.log" 2>&1
rc=$?; say "ab rc=$rc rows $(wc -l < "$OUT/ab.jsonl" 2>/dev/null)"
# A kernel that hung (ab.py --hang-s exits through faulthandler, or the timeout fired) leaves the cores waiting.
# Rerun inside the same booking without the hung arm (ab.py --after-hang): the other arms keep their read, and a
# rerun with rows also shows the chip runs again. With too little time left, or a rerun that fails, reopen the
# chip on the stock kernel only, so the next row starts from a reset, working chip.
if [ $rc -ne 0 ] && { grep -q "Timeout (" "$OUT/ab.log" || [ $rc -ge 124 ]; }; then
  say "HANG: $(grep -E "^# (warm|time)" "$OUT/ab.log" | tail -1)"
  left=$(( T0 + TO + 120 - $(date +%s) - 20 )); rr=1
  if [ $left -ge 75 ]; then
    ( export PYTHONPATH=$T TT_METAL_LOGS_PATH=$OUT/tt-logs TT_METAL_CACHE=$OUT/cache XDG_CACHE_HOME=$OUT/xdg
      cd "$OUT" && timeout -s TERM $left $PY $T/perf/opendde_v2/wcsdpa/ab.py "$OUT/rerun" "$@" \
        --after-hang "$OUT/ab.log" ) > "$OUT/rerun.log" 2>&1
    rr=$?; say "rerun rc=$rr rows $(wc -l < "$OUT/rerun/ab.jsonl" 2>/dev/null): $(grep "^# after-hang" "$OUT/rerun.log" | tail -1)"
  fi
  left=$(( T0 + TO + 120 - $(date +%s) - 10 ))
  if [ $rr -ne 0 ] && [ $left -ge 30 ]; then
    ( export PYTHONPATH=$T TT_METAL_LOGS_PATH=$OUT/tt-logs TT_METAL_CACHE=$OUT/cache XDG_CACHE_HOME=$OUT/xdg
      cd "$OUT" && timeout -s TERM $(( left < 90 ? left : 90 )) $PY $T/perf/opendde_v2/wcsdpa/ab.py "$OUT/recover" --sizes 256 \
        --rounds 1 --target-s 0.2 --arms base ) > "$OUT/recover.log" 2>&1
    say "recover rc=$? rows $(wc -l < "$OUT/recover/ab.jsonl" 2>/dev/null) (0 and 1 row = the chip runs the stock kernel again)"
  fi
fi
$BOOK rm $OWNER >/dev/null 2>&1; say DONE
